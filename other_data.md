# External data for Enveda CASMI 2026

Compiled 2026-10-21. This catalogs public datasets, structure databases, simulated spectra and pretrained models that could be added to the competition training data. For each one it gives a link, what it contains and why that matters, how it would fit into the training pipeline, and how useful it is likely to be. Only small samples were downloaded to inspect contents; nothing here has been downloaded in full.

**Usefulness scale:**
- **High:** likely to move the score directly, or the only source of something the pipeline needs.
- **Medium:** helps, but needs work, overlaps heavily with train, or helps only one part of the pipeline.
- **Low:** marginal, wrong chemistry, or mostly duplicates.

"New molecules" means first-InChIKey-block structures absent from `train.parquet`, measured on samples unless stated otherwise.

---

## Contents

1. [Shortlist](#1-shortlist-what-to-get-first)
2. [Answers to the two questions you asked](#2-the-two-questions-you-asked-adducts-and-instruments)
3. [What the competition tests and allows](#3-what-the-competition-tests-and-allows)
4. [What the training data already covers](#4-what-the-training-data-already-covers)
5. [Catalog](#5-catalog)
   - [5.1 New labelled spectra](#51-new-labelled-spectra-not-in-train)
   - [5.2 timsTOF and Bruker data](#52-timstof-and-bruker-data)
   - [5.3 Same molecule on several instruments, adducts or energies](#53-same-molecule-on-several-instruments-adducts-or-energies)
   - [5.4 Weakly labelled (propagated) spectra](#54-weakly-labelled-propagated-spectra)
   - [5.5 Benchmarks and curated ML datasets](#55-benchmarks-and-curated-ml-datasets)
   - [5.6 Pretrained models](#56-pretrained-models)
   - [5.7 Unlabelled spectra](#57-unlabelled-spectra-for-pretraining-and-timstof-adaptation)
   - [5.8 Structure databases](#58-structure-databases-candidate-pools-and-generator-corpora)
   - [5.9 Simulated spectra and forward models](#59-simulated-spectra-and-forward-models)
   - [5.10 Competitor uploads on Kaggle](#510-competitor-uploads-on-kaggle)
   - [5.11 Already in train](#511-already-in-train-do-not-re-download)
   - [5.12 Ineligible or restricted](#512-ineligible-or-restricted)
   - [5.13 Ion mobility (CCS) and retention time](#513-ion-mobility-ccs-and-retention-time)
6. [How to incorporate external data](#6-how-to-incorporate-external-data)
7. [Dead ends](#7-dead-ends)
8. [Method and caveats](#8-method-and-caveats)

---

## 1. Shortlist: what to get first

| # | Source | What it adds | Pipeline role | Size | Usefulness |
|---|---|---|---|---|---|
| 0 | **Relabel hidden timsTOF rows in train** (no download): `gnps` rows with `instrument_type == "ToF"`, plus about 295 MassBank mFam rows | 26.8k timsTOF spectra, including the only timsTOF water-loss adducts | Instrument tokens, cross-instrument pairs | 0 | High |
| 1 | [CASMI 2022](#casmi-2022) | 497 structures, **394 new**, mostly AnalytiCon natural products, all test adducts | Library matching, training, natural-product validation | 24 MB | High |
| 2 | [COCONUT 2.0](#coconut-20) + [PubChem](#pubchem) (+ taxonomy2cid, PubChemLite, ChEBI) | The two pools the organizers name for class-2 molecules | Retrieval pool, generator corpus, priors | 0.2–3 GB after filtering | High |
| 3 | [ISDB](#isdb-in-silico-spectral-database-of-natural-products) | CFM-ID spectra for about 1M LOTUS/Wikidata natural products | Spectrum re-ranking of class-2 candidates | 1.7 GB (summed) to 49 GB | High |
| 4 | [DreaMS weights](#dreams) + [MIST 2026](#mist-2026-release) | Pretrained spectrum encoder and fingerprint predictor, both host-approved | Stage-1 initialization | 1–16 GB | High |
| 5 | [ms-pred (ICEBERG/GLACIER)](#ms-pred-iceberg-20-glacier-marason-scarf) / [FIORA](#fiora) code, retrained on train | A timsTOF-aware forward model; none exists publicly | Candidate re-ranking, synthetic spectra | code | High |
| 6 | [MultiMS2](#multims2) | 43.7k beam-type QTOF spectra at **20/40/60 eV** (the test's energies), both polarities, many adducts | Instrument and energy correction, extra pairs | 77 MB | High |
| 7 | [GNPS REFRAME Orbitrap libraries](#gnps-reframe-positive--negative-orbitrap) | Same lab and same plates as train's timsTOF REFRAME library | Orbitrap↔timsTOF paired data | 23 MB | High (for correction) |
| 8 | [TIMS-Bench](#tims-bench) plant spike-ins + public timsTOF studies | 39 natural products on Enveda's instrument (35 have no train timsTOF spectra) | Held-out timsTOF natural-product validation, unlabelled timsTOF data | range-read from a 9.1 GB zip | High (validation) |
| 9 | [UC Davis natural-product libraries on MoNA](#uc-davis-natural-product-libraries-on-mona) + [VF-NPL Q Exactive](#vf-npl-vaniyafiehn-natural-product-library) | Natural products on QTOF and Orbitrap, many adducts; spectra mostly absent from train | Cross-instrument and cross-adduct natural-product pairs, library matching | about 200 MB | Medium–High |
| 10 | [MassBank 2026.03](#massbank-release-202603-cyanometdb-and-others) | 3.1k CyanoMetDB natural-product spectra, about 75% new molecules | Library matching, training | 137 MB MSP | Medium–High |
| 11 | [MassIVE/MetaboLights timsTOF natural-product runs](#massive-timstof-natural-product-datasets) | The only sizeable unlabelled timsTOF natural-product spectra | Self-supervised domain adaptation | GBs per study | High (effort) |
| 12 | [MassSpecGym molecule sets / MS-GPT 100M](#58-structure-databases-candidate-pools-and-generator-corpora) | Millions of SMILES with fingerprints | Stage-2 fingerprint→SMILES pretraining | 0.7–21 GB | High |
| 12b | [BOKU flavonoid library](#boku-flavonoid-and-prenylated-flavonoid-library) | About 80–140 new flavonoids and prenylated flavonoids, 10–11 energies each, incl. `[M-H2O-H]-` | Library matching, training, energy mapping | 19 MB | Medium–High |
| 13 | [GNPS-LIBRARY recent deposits](#gnps-library-recent-deposits) | Natural-product spectra deposited after the train snapshot | Library matching, training | 143 MB | Medium |
| 14 | [GNPS-SUSPECTLIST](#gnps-suspectlist) / [multiplex libraries](#multiplex-synthesis-libraries) / [N-acyl-dipeptides](#n-acyl-dipeptides) | Hypothesised natural products and analogs (weak labels) | Down-weighted training, candidate corpus | 0.4–1 GB | Medium |

---

## 2. The two questions you asked: adducts and instruments

### Same molecule, different adducts

**Train already covers this well for common adducts.** 151k of its 276k molecules have two or more adducts, and 60% of `enveda-180` molecules do.

**The gap is the rarer test adducts on timsTOF.** The test uses three water-loss adducts:

| Adduct | timsTOF spectra in train |
|---|---|
| `[M-H2O+H]+` | 1,398 |
| `[M-2H2O+H]+` | 555 |
| `[M-H2O-H]-` | **1** |

Water-loss adducts are common for glycosides and terpenoids. Sources that add multi-adduct natural-product data:
- [VF-NPL Q Exactive](#vf-npl-vaniyafiehn-natural-product-library): every compound as `[M+H]+`, Na, K and NH4, plus `[M-H]-`.
- [UC Davis HCD natural-product library](#uc-davis-natural-product-libraries-on-mona): includes `[M-H2O+H]+`, `[M+Cl]-` and acetate.
- [CASMI 2022](#casmi-2022): six test adducts.
- [MultiMS2](#multims2): many adducts per compound.
- [GNPS-IIMN-PROPOGATED](#gnps-iimn-propogated): additional adducts of known library compounds.
- [N-acyl-dipeptides](#n-acyl-dipeptides): includes `[M-H2O+H]+`.
- [Multiplex libraries](#multiplex-synthesis-libraries): include `[M+H-H2O]+`.
- [TIMS-Bench plant spike-ins](#tims-bench): `[M-H2O+H]+`, Na, K, NH4 on timsTOF.

Only the [BOKU flavonoid library](#boku-flavonoid-and-prenylated-flavonoid-library) and the [CEMBIO oxylipin library](#cembio-oxylipin-iimn-library) (29 spectra) add `[M-H2O-H]-`, in small numbers; nothing public adds it in volume. Ion Identity Molecular Networking on raw timsTOF natural-product runs ([5.7](#57-unlabelled-spectra-for-pretraining-and-timstof-adaptation)) can mine adduct groups without labels.

### Same molecule, different instruments

**Train is the best source, once relabelled.** Counting `gnps` "ToF" rows as timsTOF:
- 4,824 molecules have timsTOF and Orbitrap spectra.
- 1,321 have timsTOF and QTOF spectra.
- 6,076 (molecule, adduct) pairs have timsTOF plus another instrument.
- All 250 `enveda-np-examples` natural products also appear in other libraries (55.6k spectra). For 483 of their 519 (molecule, adduct) pairs, the same adduct was also measured on another instrument.

**How big is the instrument effect?** I measured cosine similarity for the same molecule and adduct (sqrt intensities, 0.01 Da matching, precursor region removed). This used Enveda timsTOF only:

| Pair | All train: groups | Best-matching pair (median) | All pairs (median) | NP examples: groups | Best pair | All pairs |
|---|---|---|---|---|---|---|
| timsTOF vs timsTOF (different energies) | 3,107 | 0.93 | 0.76 | 208 | 0.90 | 0.67 |
| timsTOF vs Orbitrap | 3,467 | 0.89 | 0.67 | 438 | 0.87 | 0.56 |
| timsTOF vs QTOF | 410 | 0.86 | 0.49 | 402 | 0.86 | 0.48 |

When the collision energy is matched, spectra transfer reasonably well, and energy mismatch costs more than instrument mismatch. Sodium and formate adducts transfer much worse: the median best timsTOF-vs-Orbitrap match is 0.37–0.62 for `[M+Na]+` and 0.61–0.82 for formate.

**Best external paired data:**
- [GNPS REFRAME Orbitrap](#gnps-reframe-positive--negative-orbitrap): pairs with train's timsTOF REFRAME library; 677/943 sampled positive and 834/1,312 negative molecules overlap.
- [MultiMS2](#multims2): beam-type CID in eV at the test's 20/40/60 grid.
- [UC Davis TOF vs QE alkaloid libraries](#uc-davis-natural-product-libraries-on-mona): 326 compounds on both.
- [VF-NPL](#vf-npl-vaniyafiehn-natural-product-library): QTOF, Q Exactive and LTQ.
- [MSV000087844](#massive-timstof-natural-product-datasets) + MSV000090327: *Piper* extracts, unlabelled — **correction (2026-12-03, [track3_timstof_ssl](pipeline/results/track3_timstof_ssl/README.md)):** MSV000087844 holds Orbitrap files only (no timsTOF files); the timsTOF fleX runs from the same study appear to be in MSV000090327, so pairing requires matching sample names across the two datasets.

**No open interlaboratory dataset** measures the same standards on Orbitrap, QTOF and timsTOF together. The closest are two MetaSci-standard sets:
- the [ORNL MetaSci library](#ornl-metasci-tandem-mass-spectrometry-library): 192 standards on Orbitrap and QTOF, 6 energies, several adducts;
- the MetaSci timsTOF ring-trial data ([MSV000101494](#metasci-standards-on-timstof-pro-2)).

Matching them by compound name could give the same standards on all three instrument types. The ring trial's other labs haven't deposited yet.

[Section 6.3](#63-instrument-and-adduct-correction) describes modelling approaches.

---

## 3. What the competition tests and allows

Sources: the competition Overview, Data and Rules pages, and host replies on the forum.

**The `test.parquet` in this repo is a placeholder.** All 1,213 rows are copies of `enveda-180` training rows. My earlier statements in this conversation and in `proposed_Design.md` about test adducts, energies and a 245–460 m/z range described that placeholder, not the real test.

### Hidden test

- **Size:** about 1,500 spectra of about 400 molecules, 1–16 spectra each (median 3). All Bruker timsTOF.
- **Mass:** monoisotopic 157–1,159 Da (median 348).
- **Scope:** "confirmed natural products, hypothesised natural products, natural product analogs, and synthetic molecules that might plausibly occur in nature" from plants, mammals and microbes.
- **Closest training data:** the organizers call `enveda-180` "a different region of chemical space from the test molecules" (it is the Enamine HLL-200 screening library). They describe `enveda-np-examples` as "the closest library to the test set".
- **Novelty classes** (the mix is hidden):
  1. The structure has public reference spectra.
  2. The structure is in PubChem or COCONUT but has no public spectra.
  3. The structure is not in PubChem.
- **Adducts:** `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`.
- **Collision energy:** eV lists. A single value is one acquisition; several values (e.g. `[20,40,60,80]`) mean merged spectra. `enveda-np-examples` uses 20, 35, 40, 60, 80, 20;50, 20;40;60 and 20;40;60;80.
- **Cleaning:** minimal. Peaks above precursor + 2 Da are removed. Spectra are dropped if their base peak is below 1,000 counts or their precursor is inconsistent.
- **Metric:** mean reciprocal rank over 25 guesses, matched on the InChIKey first block after RDKit tautomer canonicalization (RDKit 2026.03.3).

### Eligibility

- **Format:** notebook only, at most 9 hours on CPU or GPU, internet disabled. "Freely & publicly available external data is allowed, including pre-trained models." External data therefore has to be attached as a Kaggle dataset, so size and redistribution rights matter.
- **Rules page:** anonymous visitors see only Kaggle's Foundational Rules. Section 6 there is "Submission Code Requirements": any open-source code used must carry an OSI-approved licence that doesn't restrict commercial use. Forum posters quote a competition-specific section 2.6 (Kaggle's standard "External Data and Tools" clause: publicly available, equally accessible, minimal cost), which I could not see directly.

Host rulings on the forum, which decide eligibility in practice:

| Item | Allowed? | Thread |
|---|---|---|
| Open data with non-commercial licences (e.g. CC BY-NC) | Yes, since about 17 Oct 2026 | [750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330) |
| CC BY-SA, "other" or unspecified licences | "Should be fine" | [748363](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748363), [745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228) |
| Newer GNPS / MassBank / MoNA releases | Yes | [745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228) |
| `train.parquet` and models trained on it | Yes | [745841](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745841), [742265](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265) |
| Enveda-180 Zenodo release | Yes | [745148](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148) |
| PubChem, COCONUT | Yes | [741857](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857), [745072](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) |
| ChEBI, LIPID MAPS, HMDB | Yes | [745841](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745841), [750252](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750252) |
| MassSpecGym and models trained on it (incl. MassSpecGym-trained ICEBERG/GLACIER) | Yes | [742991](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991), [744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338) |
| DreaMS weights | Yes | [745604](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745604), [749217](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749217) |
| CFM-ID 4 and spectra generated with it (e.g. from COCONUT) | Yes | [743774](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774), [741912](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912) |
| ICEBERG PubChem atlas spectra (ship the subset used plus the generating code) | Yes | [745134](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134) |
| GNPS-NIST14-MATCHES | Yes (grandfathered) | [745832](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745832) |
| Third-party weights or fine-tunes | Only if the original training code and permitted training data are available | [742265](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265), [749217](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749217) |
| **NIST** (any version), models trained on it, newly made NIST-derived data | **No**: "any solution using or trained on NIST will be disqualified" | [744470](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470), [745832](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745832) |
| **METLIN and vendor libraries** (Thermo/mzCloud, Bruker, SCIEX) | **No** | [742193](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193), [745072](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) |
| SIRIUS and CSI:FingerID | **No**; models trained only on public libraries are allowed (give a version number or download date for each source) | [751373](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/751373) |
| Automated, unsupervised processing across test spectra at inference time | Yes | [752297](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752297) |
| Reproducibility of intermediates | Required; bit-identical results are not required | [753662](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662), [753775](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753775), [756893](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756893) |
| GNPS multiplex synthesis library, and an index built from PubChem and COCONUT | Yes | [757307](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757307), [757309](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757309) |
| PubChem depositor flag, and historical CASMI records | Yes | [760328](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760328), [760376](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760376) |
| Class 3 molecules (definition) | Must be found by de novo generation (not database retrieval) | [761105](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105) |
| Enumerated derivatives (offline or at inference time) | Yes; class labels do not affect scoring | [761952](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761952) |
| Open language models with undocumented training data | **No** (counts as not reproducible; non-reproducible submissions may be removed) | [760387](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760387), [752541](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752541) |

A participant keeps a summary table at [748270](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748270).

**Practical consequences:**
- Check each dataset for NIST-derived members before use. TIMS-Bench `all_sorted_library_spectra.parquet`, MassFormer's `proc_nist20_outlier.tgz` and the Hugging Face set `wchen99998/msms_nist_disjoint_probe_retrieval_*` all contain NIST material.
- Avoid ML use of files downloaded directly from Enamine, whose terms of use (§15) ban it. Get Enamine structures through PubChem instead.

---

## 4. What the training data already covers

### Where each training library comes from

| `ingest_lib` | Spectra | Molecules | Instruments | ≥2 adducts | Both polarities | Identified source |
|---|---|---|---|---|---|---|
| enveda-180 | 1,153,785 | 182,941 | timsTOF Pro 2 | 60% | 37% | [Zenodo 21346580](https://zenodo.org/records/21346580), Enamine HLL-200 compounds |
| pluskal_ms2 | 527,581 | 46,821 | Orbitrap | 49% | 44% | MSnLib v8, all 9 compound sets, MS2 level only ([Zenodo 21105617](https://zenodo.org/records/21105617)) |
| riken | 347,171 | 15,892 | QTOF, Orbitrap | 54% | 32% | MS-DIAL MSP kit VS19, experimental ([Zenodo 13261737](https://zenodo.org/records/13261737)) |
| gnps | 220,849 | 45,750 | Orbitrap, QTOF, **timsTOF (labelled "ToF")** | 35% | 16% | GNPS non-propagated libraries |
| massbank | 101,727 | 9,180 | QTOF, Orbitrap, QqQ | 35% | 32% | MassBank EU up to release 2025.10 |
| mona | 92,416 | 11,681 | Orbitrap, QTOF | 47% | 37% | MoNA experimental; records without an instrument may have been dropped (hypothesis) |
| spectraverse | 50,933 | 9,631 | QTOF, Orbitrap, ion trap | 16% | 12% | Non-duplicate slice of Spectraverse 1.0.x |
| msdial | 40,765 | 9,127 | mixed | 41% | 28% | MS-DIAL public collections |
| drug_plus | 2,545 | 2,539 | unknown | 0% | 0% | Drug Plus ([Zenodo 7531170](https://zenodo.org/records/7531170)) |
| enveda-np-examples | 1,184 | 250 | timsTOF | 64% | 52% | Enveda, same instrument and pipeline as the test |
| masaryk | 652 | 416 | Orbitrap | 0% | 0% | RECETOX exposome library, ESI+ ([Zenodo 6325572](https://zenodo.org/records/6325572)) |

**Hidden timsTOF data:** the 26,534 `gnps` spectra (8,853 molecules) with `instrument_type == "ToF"` come from GNPS-ION-MOBILITY-LIBRARY (20,350 spectra) and GNPS-REFRAME-DRUG-CCS-LIBRARY (6,844). Both are CC0.
- GNPS docs: timsTOF Pro 2, positive mode, processed with MetaboScape 2025b.
- The ReFRAME raw data is [MSV000098263](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000098263) (CC0, 51.5 GB in 751 TDF runs; previously listed as 48 GB). The raw source of the ION-MOBILITY library is not confirmed.
- **Collision energy is missing in train, and the sources disagree:** GNPS docs say 20 and 40 eV for REFRAME-DRUG-CCS, while the deposited acquisition method shows TIMS stepping at 20 + 50 eV. Treat it as a merged low/high energy pair.
- Adducts: `[M+H]+` 18,834, `[M+Na]+` 3,684, `[M-H2O+H]+` 1,374, `[M+NH4]+` 1,145, `[M+K]+` 735, `[M-2H2O+H]+` 547.
- The first spectrum of the TIMS-Bench REFRAME file is identical to GNPS CCMSLIB00016263945. All 5,356 TIMS-Bench REFRAME molecules sit under gnps "ToF".

**More hidden timsTOF data in `massbank`:** mFam contributor records come from a Bruker timsTOF but carry the wrong labels.
- **MC11:** 277 records from "TIMS-TOF Pro, Bruker" (plant-metabolite standards, IPB Halle, 50 eV, both polarities), labelled `LC-ESI-QTOF`.
- **MC16:** 14 records from "Bruker timsTOF" at 20/50 eV, labelled `LC-ESI-ITFT`.
- **Matching in train:** I confirmed 281 rows / 173 molecules with `collision_energy_orig == "50eV"` and `LC-ESI-QTOF` (roughly MC11), and exactly 14 rows / 12 molecules with `"20/50eV"` and `LC-ESI-ITFT` (MC16).
- **Exact match:** use the record files at [MassBank-data/mFam](https://github.com/MassBank/MassBank-data/tree/main/mFam) (`MSBNK-mFam-MC11_*`, `MC16_*`) and join on InChIKey and precursor m/z.

### Coverage of the ten test adducts

timsTOF counts include the gnps "ToF" rows.

| Adduct | Train spectra | timsTOF |
|---|---|---|
| `[M+H]+` | 1,324,585 | 607,910 |
| `[M-H]-` | 465,688 | 185,023 |
| `[M+Na]+` | 178,092 | 19,721 |
| `[M+CH2O2-H]-` | 83,188 | 24,661 |
| `[M+NH4]+` | 53,452 | 5,945 |
| `[M+Cl]-` | 27,511 | 2,414 |
| `[M-H2O+H]+` | 21,682 | 1,398 |
| `[M+K]+` | 18,955 | 1,835 |
| `[M-2H2O+H]+` | 3,439 | 555 |
| `[M-H2O-H]-` | 285 | 1 |

### Gaps external data should fill, in priority order

1. **Natural-product spectra not already in train.** Any public spectrum of a test molecule turns a class-1 molecule into a library hit.
2. **Natural products on timsTOF,** and cross-instrument or cross-energy pairs of natural products, to learn a correction toward timsTOF.
3. **Rarer test adducts,** especially water losses and negative-mode adducts, for natural products.
4. **Natural-product structure pools** for class 2, and natural-product-like generator corpora for class 3.
5. **Unlabelled timsTOF natural-product spectra** for self-supervised adaptation.

---

## 5. Catalog

### 5.1 New labelled spectra (not in train)

#### CASMI 2022
**Usefulness: High**
- **Links:**
  - https://fiehnlab.ucdavis.edu/casmi (Google Drive: mzML plus answer key `MetSoc2022_CASMI_Workshop_Challenges_KEY_ALL_FINAL.xlsx`)
  - Processed copy in MassFormer's [Zenodo 8399738](https://zenodo.org/records/8399738): `casmi_2022.tgz` 24 MB (per-run MSP plus `all_meta_results.csv`) and `proc_casmi_2022.tgz` 200 MB. Use only the CASMI files; that record also holds `proc_nist20_outlier.tgz`, which is NIST-derived.
- **Contains:**
  - 500 challenges covering 497 structures: 409 AnalytiCon natural products and 91 eMolecules compounds.
  - Thermo Orbitrap LC-DDA, both polarities. Target spectra must be pulled from mixture runs by precursor m/z and retention time.
  - Adducts (answer key, verified): `[M+H]+` 177, `[M-H]-` 108, `[M+NH4]+` 67, `[M+FA-H]-` 67, `[M+Na]+` 60, `[M+Cl]-` 21. All are test adducts.
- **Why it matters:**
  - **394 of 497 structures are not in train** (I recounted this from the answer key).
  - The chemistry (terpene glycosides, alkaloids, flavonoids) is very close to the test's natural-product scope.
  - Its spectra are public, so if any hidden test molecule is a CASMI 2022 compound, it is class 1.
- **How to use:**
  - Add as reference spectra for library matching.
  - Hold out as a natural-product validation set (realistic: mixtures, other instrument, test adducts). Later fold it into training.
- **Notes:** the original page states no licence ("anyone can utilize"); the Zenodo copy is CC BY 4.0. Verified.

#### MassBank release 2026.03 (CyanoMetDB and others)
**Usefulness: Medium–High**
- **Link:** https://github.com/MassBank/MassBank-data/releases/tag/2026.03 (`MassBank_NISTformat.msp` 137 MB, `MassBank.json` 534 MB)
- **Contains:**
  - About 3,126 new CyanoMetDB records (`MSBNK-EAWAG-EC*`, `-ED*`, `MSBNK-MLU-ED*`): cyanobacterial natural products such as microcystins, anabaenopeptins, micropeptins, aeruginosins and bartolosides.
  - Orbitrap (Exploris 240, QE Plus), `[M+H]+` and `[M-H]-`, NCE ladders from 15–80%. Sampled masses are 298–1,313 Da.
  - Also Shim-MassBank (1,139 spectra), MSSJ (287) and Qingdao (14; 13 of 14 molecules new).
- **Why it matters:** genuinely new natural products (23 of 30 sampled molecules are new). Train's `massbank` stops at 2025.10.
- **How to use:** add as reference and training spectra. Down-weight anything above 1,159 Da. Convert NCE to eV with the same formula train uses.
- **Notes:** CC BY-SA on sampled records (allowed). Verified on 32 records.

#### BOKU flavonoid and prenylated-flavonoid library
**Usefulness: Medium–High**
- **Links:** [Zenodo 16762591](https://zenodo.org/records/16762591) (CC BY 4.0, one 18.8 MB MGF, verified); companion paper Metabolites 2025 (PMC12471768)
- **Contains:**
  - About 7.7–8k spectra (verified from samples) of about 350–420 compounds (estimate; the count is only in the paper's Supplementary Table S1). Flavonoids, prenylated flavonoids and phenylpropanoid glycosides.
    - Many are NMR-confirmed isolates from *Paulownia tomentosa* (mimulones, diplacones, tomentodiplacones, paulodiplacones).
    - The rest are commercial flavonoids.
  - Orbitrap IQ-X and Q Exactive HF. HCD at 10–100 eV in 10 eV steps plus stepped 20/45/70, and some ion-trap CID.
  - Adducts `[M+H]+`, `[M-H]-`, `[M-H2O+H]+`, `[M+NH4]+`, `[M+HCOOH-H]-`, **`[M-H2O-H]-`**, `[2M+Na]+`, `[M]+`.
  - Every record has SMILES and InChIKey (built with RMassBank).
- **Why it matters:**
  - Prenylated flavonoids are poorly represented in train.
  - Each compound has 10–11 energies, several adducts and both polarities, including the rare `[M-H2O-H]-`.
  - Not in MassBank or GNPS.
  - In the first 5 MB, 48 of 114 molecules (42%) were new; overall about 80–140 new compounds. Seven are `enveda-np-examples` compounds.
- **How to use:**
  - Parse the MGF; its headers use `KEY: value`, so normalize to `KEY=value`. Map `[M+HCOOH-H]-` to `[M+CH2O2-H]-`.
  - Use for library matching, training, and energy mapping on natural products. Drop the ion-trap CID.
  - `PEPMASS` is computed from the structure, not measured: it is within 0.27 ppm of theoretical on all 3,419 checked records. So `precursor_error_ppm` carries no information. Intensities are raw counts, so `base_peak_intensity` is available. Peaks are RMassBank-processed (median 17 per spectrum). Standardize the stereo `SMILES` with RDKit, because train's `normalized_smiles` has no stereo.

#### Sea cucumber triterpene glycoside library
**Usefulness: Medium**
- **Link:** [Popov et al., Metabolites 2023, 13, 783](https://doi.org/10.3390/metabo13070783), supplementary materials. The cited MetaboLights MTBLS7506 is not public.
- **Contains:**
  - 494 MS/MS spectra of 191 isolated marine natural products, on a **Bruker Impact II QTOF**.
  - Collision energies at 75/100/125% of a base value; mostly negative mode (`[M-H]-`, `[M-Na]-`, multiply charged sulfated glycosides).
  - Formats: per-compound and merged MGF, a Bruker `.mlb` and mzML. Structures are in Table S3.
- **Why it matters:** entirely new marine natural products (0 of 8 resolved names are in train) on a Bruker instrument.
- **How to use:** download the supplement manually (MDPI blocks scripts). Map names to structures from Table S3. Keep the subset within the test's mass range and singly charged ions.
- **Notes:** CC BY 4.0 article. Files not downloaded.

#### GNPS-LIBRARY recent deposits
**Usefulness: Medium**
- **Link:** https://external.gnps2.org/gnpslibrary/GNPS-LIBRARY.mgf (143 MB, refreshed 2026-10-20)
- **Contains:** community deposits. Spectra from about `CCMSLIB000174xxxxx` onward are partly missing from train. In the last 3.5 MB, 67 of 477 spectra were of new molecules, mostly natural products from individual labs.
- **Why it matters:** cheap natural-product additions; expect hundreds of new spectra.
- **How to use:** diff by spectrum ID against train, then add the new spectra for matching and training. Re-run this diff shortly before the deadline.
- **Notes:** CC0 by default for spectra contributed directly to GNPS ([GNPS docs](https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/)); third-party imports keep their own licences. Verified by 9 offset samples.

#### CleaD library
**Usefulness: Medium**
- **Link:** [Zenodo 17852375](https://zenodo.org/records/17852375) (2025-12-08, CC BY 4.0), `Library .msp.zip` 1.28 GB: four MSPs (Pos/Neg × CID/EAD). Distributed with MS-DIAL.
- **Contains:**
  - Natural-product and traditional-Chinese-medicine standards (e.g. humulone, evodiamine, mangiferin, bruceine A, arnicolide D) on a SCIEX ZenoTOF, CID and EAD.
  - About 9,220 records. Peak lists are near-profile.
  - **No SMILES or InChIKeys:** names must be mapped to structures (PubChem mapped 70 of 72 sampled names).
- **Why it matters:** natural-product spectra on a beam-type QTOF, similar in physics to timsTOF CID. About 11% of mapped molecules are new.
- **How to use:**
  1. Map names to structures and verify by formula and precursor mass.
  2. Keep CID only, centroid and denoise.
  3. Use mainly for instrument transfer, secondarily for matching.
- **Notes:** verified (zip directory and first chunk).

#### N-ACYL-DIPEPTIDES
**Usefulness: Medium**
- **Link:** https://library.gnps2.org/api/libraries/N-ACYL-DIPEPTIDES/mgf (GNPS2 only, imported 2026-08-13)
- **Contains:** 5,225 spectra of 1,016 structures. Orbitrap Exploris 120, HCD, positive mode, m/z 274–662. Adducts `[M+H]+`, `[M-H2O+H]+`, `[M+NH3+H]+`, `[M+Na]+`. Made by multiplex synthesis; some entries are marked "conflicting annotations".
- **Why it matters:** all 1,016 molecules are new, and they are hypothesised mammalian/microbial metabolites, which fits the test scope.
- **How to use:** down-weighted training pairs, plus structures for the generator corpus.
- **Notes:** no licence stated anywhere (GNPS2-native library; GNPS2 docs are silent), so likely CC0 by GNPS convention. Count verified from the API (5,225).

#### GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB
**Usefulness: Medium–Low**
- **Link:** `https://library.gnps2.org/api/libraries/GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB/mgf` (the external.gnps2.org MGF returns 404). A third-party import, so it carries the LIPID MAPS licence: CC BY 4.0.
- **Contains:** 1,638 spectra of 405 structures, mostly oxylipins and sterols, 90% `[M-H]-`.
- **Why it matters:** 178 of 405 molecules are new, and these are mammalian lipid mediators, which are in the test scope.
- **How to use:** add after removing deuterated (d7) standards.
- **Notes:** verified.

#### Smaller new or partly new libraries

| Library | Link | Contents | New molecules | Usefulness |
|---|---|---|---|---|
| CASMI 2017 | [Organiser](http://www.casmi-contest.org/2017/); [recovered files and full audit](results/casmi2017_overlap/README.md) | 243 challenges, 170 canonical molecules; 1–45 Waters SYNAPT QTOF, 46–243 Waters HDMS SYNAPT MSᴱ | 21 absent from both competition train and cleaned reference (17 + 4 by group); 20 also absent from MassSpecGym and existing evaluation/alias sets (17 + 3) | Small transfer supplement; precursor/adduct handling still needs review |
| CASMI 2013 / 2014 | casmi-contest.org | 18 / 42 structures | 1 each | Low |
| GNPS-SYNTHESIS-CARNITINES | external.gnps2.org/gnpslibrary (CC0) | acylcarnitines: 1,003 spectra in the GNPS2 API, but 1,559 spectra / 851 structures in the external MGF | 92% | Low–Medium |
| DRUGS-OF-ABUSE-LIBRARY | external.gnps2.org/gnpslibrary | QTOF | 45% | Low |
| GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE | external.gnps2.org/gnpslibrary | drugs and bioactives | 25–48% | Low |
| TUEBINGEN-NATURAL-PRODUCT-COLLECTION (latest) | external.gnps2.org/gnpslibrary | natural products, Orbitrap | 9% | Low–Medium |
| Utrecht Endogenous Metabolite Spectral Library | [Zenodo 21394919](https://zenodo.org/records/21394919) (2026-07, CC BY) | 101 compounds, 2,324 spectra, QE-HF | not checked | Low |
| MoNA Dipeptide_pos/neg (Fiehn) | [MoNA downloads](https://mona.fiehnlab.ucdavis.edu/downloads) | 836 spectra | about 50% | Low |
| ExpoLib 1.0 | [Zenodo 20715576](https://zenodo.org/records/20715576) (CC BY) | about 174 toxicants incl. mycotoxins and plant toxins; ZenoTOF CID 20–70 V in 5 V steps; `[M+Cl]-`, `[M+H-H2O]+` | 12% | Low–Medium (clean energy ladder) |
| Steroid CID/EAD library | [MSV000100658](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000100658) | 949 spectra of 43 steroids, ZenoTOF CID 10–100 eV | 6 of 43 | Low–Medium |
| HRMS extractables and leachables library | [Zenodo 21260530](https://zenodo.org/records/21260530) | not natural products | — | Low |
| Snyder lab in-house MS2 libraries (Stanford; shipped with tidymass/metid) | [mpsnyder_hilic_ms2.rda](https://www.shen-lab.org/ms2_data/mpsnyder_hilic_ms2.rda), `mpsnyder_rplc_ms2.rda` (about 1 MB each; package GPL-3, data licence unspecified) | 4,617 Q Exactive Plus spectra at NCE 25/35 and 25/50, both polarities, with RT; SMILES/InChIKey for about 90%. About half the entries are labelled from the iPOP cohort, so not every spectrum is confirmed to be a standard | 140 of 704 (20%; glucuronides, sulfates, acylcarnitines, hydroxy fatty acids) | Low–Medium (mammalian metabolites). **Admitted to the combined table on 28 October 2026**: cleaned since 26 October but held as flagged only because the data licence is unspecified, which the user accepted; 2,938 spectra kept, 129 molecules new to the table (`results/clean/README.md`, "The admission of 28 October 2026") |
| margheRita bundled library (CNR / San Raffaele) | [github emosca-cnr/margheRita](https://github.com/emosca-cnr/margheRita) `inst/extdata/mRlib_*.rds`; [Zenodo 20429563](https://zenodo.org/records/20429563) (GPL-3) | 1,841 SWATH-derived entries for 577 structures, 5 LC columns, both polarities, several energies (instrument probably SCIEX TripleTOF, unconfirmed) | 28 of 577 | Low. **Admitted to the combined table on 28 October 2026**: cleaned since 26 October but held as flagged only for its licence (data unspecified, the package GPL-3), which the user accepted; 1,841 spectra kept, 23 molecules new to the table, flagged `instrument_unknown` per row (`results/clean/README.md`, "The admission of 28 October 2026") |
| Lübeck MS2 library | [Mendeley 9m89d3wjj5](https://data.mendeley.com/datasets/9m89d3wjj5/1) (CC BY 4.0, 8.3 MB mzVault) | 506 standard metabolites, more than 4,000 Q Exactive HCD spectra at six NCEs (10–75) | about 1% | Low (energy ladders only) |
| Raw natural-product standard runs on MassIVE (metadata only) | MSV000102226 (terpenoid standards, Q Exactive, 2026), MSV000090458 (Botanical Compound Library), MSV000095487 / MSV000095507 (lindenane standards), MSV000089865 (*Streptomyces* antibiotics), MSV000087547 (limonoids), MSV000088299 (natural-product ion-mobility evaluation), MSV000096574 (fungal siderophores); CNPs-MFSA daphnane/tigliane standards (github MiZhang47/CNPs-MFSA, raw MSV000098515) | small sets needing MS2 extraction and name→structure mapping | likely many | Low (low yield per set) |
| Daphnane diterpenoid + limonoid standards (Otsuki et al.) | [MSV000098518](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000098518) (CC BY, raw; metadata xlsx with names/formulas) | 58 daphnanes + 3 limonoids, single-standard Q Exactive DDA at 15 eV (+) / 10 eV (−) | 24 of 27 resolvable names | Low–Medium (rare natural products; needs MS2 extraction and name→structure mapping) |
| Plant Metabolite Spectral Library (Li…Chen, IJMS 2023) | [MSV000090829](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000090829) / [Zenodo 6916522](https://zenodo.org/records/6916522) (CC BY, 5.9 MB mzVault SQLite) | 506 compounds, 1,897 HCD spectra, LTQ Orbitrap Elite | about 1% | Low |
| Lindenane sesquiterpenoid standards | MSV000089360 / MSV000089416 | 14 compounds × 4 energies, Agilent 6520 QTOF; structures only in a .docx | not computed | Low |
| THSTI standards | MSV000088661 (metabolites), MSV000100508 (4,519 ToxCast chemicals) | Thermo Fusion RP/HILIC raw data with plate maps | not computed | Low |
| MassBank Human (Shin-MassBank) | [github Shin-MassBank/MassBank-Human](https://github.com/Shin-MassBank/MassBank-Human), [Zenodo 22968507](https://zenodo.org/records/22968507) (CC BY-NC-SA) | averaged DDA spectra from about 100 human datasets, auto-annotated at confidence L2/L3 | partly in train | Low |
| MassBank-data `dev` branch (unreleased) | [github MassBank/MassBank-data](https://github.com/MassBank/MassBank-data) | Eawag 2026 (about 670 records, Exploris 240, PFAS/environmental), MUI PSY-SUB (1,000 new psychoactive substances, TripleTOF), ClassyFire classes | mostly new | Low (not natural products) |
| NIST plasticizer APCI-timsTOF library | data.nist.gov mds2-4111 | 77 timsTOF + 19 other spectra, 87 compounds | 34 | Low; ask the host first because of the NIST ban |
| MSnLib MSn trees (MS3+) | [Zenodo 21105617](https://zenodo.org/records/21105617) `*_msn.mgf` (about 6.8 GB) | deeper fragmentation of train's MSnLib molecules | 0 | Low (auxiliary fragment tasks only) |

### 5.2 timsTOF and Bruker data

#### TIMS-Bench
**Usefulness: High (as validation and domain data)**
- **Links:** [Zenodo 20816379](https://zenodo.org/records/20816379) (CC BY 4.0, one 9.1 GB zip; members can be extracted by range request), https://github.com/enveda/tims-bench (Apache-2.0). Raw: [MSV000101619](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000101619) (45 plant natural products at 3 amounts), MSV000101615 (NIST SRM 1950 spike-in).
- **Contains:**
  - `plant_spikein_lib.pq`: 290 timsTOF Pro 2 spectra of 39 plant natural products (e.g. withaferin A, cinchonidine, madecassic acid, catharanthine, colchicine, piperine, sanguinarine). Adducts `[M+H]+`, Na, K, NH4, `[M-H2O+H]+`, `[M-H]-`.
  - `reframe_ms2s_with_ccs.parquet`: 7,219 spectra, identical to train's gnps "ToF" REFRAME data.
  - `reframe_smiles_list.csv`: about 12k ReFRAME drugs, about 3.6k not in train, structures only.
  - Harmonized feature tables and MGFs for 10 public timsTOF studies.
- **Why it matters:**
  - Enveda's own timsTOF natural-product data.
  - All 39 natural products are in train from other instruments, but only 4 have train timsTOF spectra and only 4 overlap `enveda-np-examples`. That makes it a clean held-out test of Orbitrap/QTOF→timsTOF transfer.
- **How to use:** validation of instrument transfer. Use the 10 study MGFs as unlabelled timsTOF data.
- **Notes:** **do not use `all_sorted_library_spectra.parquet`**, which includes NIST23-derived spectra. Verified (zip directory; three members extracted).

#### Enveda-180 public release
**Usefulness: Medium**
- **Links:**
  - [Zenodo 21346580](https://zenodo.org/records/21346580) (latest, 2026-07-13) and [20436851](https://zenodo.org/records/20436851) (v1.0.0). CC BY 4.0, host-approved.
  - https://github.com/enveda/enveda-180 (MIT)
  - [MSV000102122](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000102122) (raw, 443 GB)
  - A MoNA copy tagged "Enveda-180" (1,158,293 spectra)
- **Contains:**
  - 184,944 compounds; 20/40/60 eV and stepped energies; both polarities.
  - Files: filtered parquet 366 MB, full parquet 2.6 GB; also MGF, MSP and JSONL.
  - Fields not in train: CCS, 1/K0, retention time, precursor intensity, explained intensity, MS1 isotope pattern, Enamine ID, PubChem CID.
- **Why it matters:**
  - The same spectra as train (about 4.5k more), plus side information.
  - CCS and RT could serve as auxiliary training targets, but the test has no CCS or RT columns.
  - The repo's 17-adduct annotation list documents how Enveda assigns adducts.
- **How to use:** optional auxiliary heads, and a reference for Enveda's processing (peak filtering, adduct calls) when building timsTOF-like augmentation.
- **Notes:** the chemistry is screening-library, not natural products. Verified.

#### MetaSci standards on timsTOF Pro 2
**Usefulness: Medium (if annotations can be recovered)**
- **Link:** [MSV000101494](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000101494) (Aristotle Univ. Thessaloniki, April 2026)
- **Contains:**
  - 163 MetaboScape feature MGFs (MS1 + PASEF MS2, positive and negative) of MetaSci metabolite standard mixes, plus 165 CSVs with name, formula, KEGG ID, RT and m/z, but no SMILES.
  - **648 named compounds** (567 positive / 242 negative; 407 with KEGG IDs) across 84 mixes. Only 928 of 7,606 features are named.
  - 31.7 GB, 13,903 files. MassIVE marks the deposit as incomplete.
  - Part of a five-lab ring trial; only the timsTOF part is deposited so far.
- **Why it matters:** metabolite standards on the test's instrument family, and a potential future cross-lab paired set.
- **How to use:** map names or KEGG IDs to structures, match features by m/z and RT, then use as timsTOF pairs. Watch for the other labs' deposits.
- **Notes:** CC0 1.0 (verified).

#### UFZ exposomics timsTOF set
**Usefulness: Medium–Low**
- **Link:** [MetaboLights MTBLS11753](https://www.ebi.ac.uk/metabolights/MTBLS11753) (PMC12613149)
- **Contains:** 769 contaminants on timsTOF Pro 2, DDA-PASEF at 20+50 eV, 948 CCS values. Raw data only (13.6 GiB).
- **How to use:** extract MS2 with the paper's compound/RT/CCS table to get timsTOF↔Orbitrap pairs (Eawag and UFZ Orbitrap records are in train). Not natural products.
- **Notes:** the data is under the EMBL-EBI Terms of Use (free public access); only the paper is CC BY. Verified.

#### Small Bruker or timsTOF items

| Item | Link | Contents | Usefulness |
|---|---|---|---|
| MoNA "MetaboBASE" subset | MoNA downloads | 1,254 Bruker impact HD spectra of plant natural products (Noble Foundation), mostly negative, 10–60 eV; 44% of spectra absent from train; CC BY-NC-SA | Medium. **Admitted to the combined table on 28 October 2026**: held as flagged only for the non-commercial licence, which the user accepted; after cleaning and deduplication 2 of its 513 spectra remain (509 are exact copies of train's mona rows), no new molecule (`results/clean/README.md`) |
| GNPS SUMNER | external.gnps2.org/gnpslibrary | 904 impact HD spectra, 261 structures (mostly in train); third-party Bruker MetaboBASE import, CC BY-NC-SA 4.0 | Low |
| Tübingen natural-product library on impact II (raw) | MSV000093762, MSV000093503 | natural-product standard mixtures; the Orbitrap counterpart is in train | Medium (needs extraction) |
| Bile-acid timsTOF fragmentation (raw) | MSV000096291 (13.5 GB) | bile-acid standards | Low–Medium |
| 5-ASA bile-acid conjugates, timsTOF + Q Exactive | MSV000100244 | small paired set | Low |
| Surfactin C collision-energy ladders, Exploris 120 + timsTOF Pro 2 | MSV000098799 | direct energy-mapping example | Low |
| Meleagrin/roquefortine standards, timsTOF fleX | MSV000088153 | fungal natural products | Low |
| Cyanotoxin standards, impact II | MSV000094303/4/22 | — | Low |
| CBIO in-house library | [github RuibingS/inhouse-mass-spectral-library](https://github.com/RuibingS/inhouse-mass-spectral-library) (CC0, 1.1 MB MSP) | 859 Bruker maXis HD spectra, 428 structures (14% new, incl. *Pseudomonas* alkyl-quinolones and rhamnolipids); infer adducts from precursor m/z | Low–Medium |
| 32 standards, timsTOF fleX | MSV000094038/9 | — | Low |
| Synthetic alkamines, timsTOF | MSV000101120 | — | Low |

### 5.3 Same molecule on several instruments, adducts or energies

#### GNPS REFRAME-POSITIVE / NEGATIVE (Orbitrap)
**Usefulness: High (for instrument correction)**
- **Links:** https://external.gnps2.org/gnpslibrary/REFRAME-POSITIVE-LIBRARY.mgf (17.1 MB) and REFRAME-NEGATIVE-LIBRARY.mgf (5.5 MB), verified. CC0 (GNPS default). Raw: MSV000092822 (CC0, 39 GB); MSV000093469 is a re-upload of it, so download only one.
- **Contains:**
  - 9,617 positive (`[M+H]+`, Na, NH4) and 3,678 negative (`[M-H]-`) Q Exactive spectra of ReFRAME drugs.
  - Pooled-plate assignments. Names record "known structural isomers: N; isobaric peaks: N"; keep only 0/0 entries.
- **Why it matters:**
  - The same lab and the same compound plates as train's timsTOF REFRAME library: 677 of 943 sampled positive and 834 of 1,312 sampled negative molecules overlap.
  - This is the cleanest Orbitrap→timsTOF paired data available.
  - None of 800 sampled spectra are in train. GNPS types it as "propagated", which is why Kaggle excluded it. About 1.0–1.5k molecules are new (estimate).
- **How to use:** fit the energy mapping and train an Orbitrap→timsTOF translator or an instrument-invariant encoder. Drug-like chemistry, so treat it as instrument physics, not domain data.
- **Notes:** verified.

#### MultiMS2
**Usefulness: High**
- **Links:**
  - https://github.com/zamboni-lab/MultiMS2 (`data/multims2_spectra.mgf`, 77 MB)
  - [Zenodo 17417089](https://zenodo.org/records/17417089) (MIT, processing workflow)
  - [Zenodo 17250693](https://zenodo.org/records/17250693) (CC0, 6.8 GB mzML)
  - [MSV000099369](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000099369) (CC0, 41 GB raw)
- **Contains:**
  - 43,728 validated spectra of 2,899 compounds (4,210 compound–adduct pairs) from three sets: NEXUS (natural products and synthetics), Selleck and IROA MSMLS.
  - SCIEX ZenoTOF 7600, flow injection, **CID at 20/40/60 eV** plus EAD at 12/16/24 eV. Both polarities, many adducts.
- **Why it matters:**
  - A beam-type QTOF measured in eV on exactly the test's energy grid.
  - About 96% of molecules are in train, mostly as Orbitrap and QTOF, so it creates many (molecule, adduct, energy) pairs across instruments.
  - No ZenoTOF spectra are in train.
- **How to use:**
  - Drop EAD.
  - Use it to fit per-instrument energy mappings and to learn how merged `[20,40,60]` spectra relate to single-energy ones.
  - Add as training and reference spectra, tagged with an instrument family.
- **Notes:** data CC0 (`data/LICENSE`), code MIT. Verified.

#### UC Davis natural-product libraries on MoNA
**Usefulness: Medium–High**
- **Link:** [MoNA downloads](https://mona.fiehnlab.ucdavis.edu/downloads) (predefined exports; REST `https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/<id>`)
- **Contains:**

  | Library | Spectra / molecules | Notes |
  |---|---|---|
  | TOF_alkaloids_pos / neg | 565 / 344 and 150 | |
  | Alkaloids QE pos / neg | 674 / 350 and 132 | |
  | BEH C18 Natural Products Pos / Neg | 2,509 and 1,851 | superset of the alkaloids |
  | HCD NP library | 1,947 / 1,284 | adducts incl. `[M-H2O+H]+`, `[M+Cl]-`, acetate |
  | UVPD library | 1,223 / 881 | different activation; drop or tag |
  | PFP NP library | 3,524 | EAD; drop or tag |

- **Why it matters:**
  - 326 compounds were measured on both TOF and QE.
  - About 98% of molecules are in train, but 90% of sampled spectra are not, likely because train dropped MoNA records with no instrument field.
  - On-domain natural products with test adducts.
- **How to use:** natural-product cross-instrument and cross-adduct pairs, and extra reference spectra. Infer instrument from library name, because the metadata lacks it.
- **Notes:** all counts verified (JSON exports total about 33 MB). The records carry no licence field (MoNA's site licence is LGPL-3.0, a software licence), so the licence is unspecified; the host treats unspecified licences as "should be fine".

#### VF-NPL (Vaniya/Fiehn Natural Product Library)
**Usefulness: Medium–High**
- **Link:** MoNA downloads (QTOF, QExactive and LTQ exports)
- **Contains:**
  - QTOF: Agilent 6530, 10/20/40 V, 9,997 spectra, about 99% of molecules in train.
  - **QExactive:** QE HF, HCD 35/45/65, 28,260 spectra. **Every compound as `[M+H]+`, Na, K and NH4, plus `[M-H]-`.** About 27% of sampled molecules new.
  - LTQ: ion trap, 6,679 spectra.
- **Why it matters:** a complete adduct-by-energy grid for natural products, plus QTOF↔Orbitrap pairs.
- **How to use:** adduct modelling (learn `[M+Na]+` and `[M+K]+` fragmentation, which transfers poorly across instruments), energy mapping, extra spectra. Down-weight or drop the ion-trap data.
- **Notes:** counts verified (JSON export 171 MB). Records carry no licence field, so the licence is unspecified (host: "should be fine").

#### ORNL MetaSci tandem mass spectrometry library
**Usefulness: Medium (for instrument, adduct and energy correction)**
- **Links:** [doi 10.25983/3011933](https://doi.org/10.25983/3011933) (OSTI 3011933; files at `osti.gov/servlets/purl/3011933`). Paper: Kurfman, Kertesz, Cahill, JASMS 2026, doi 10.1021/jasms.5c00401.
- **Contains:** 192 MetaSci metabolite standards, each measured on a **Thermo QE-HF and a SCIEX 5600 QTOF** at 6 collision energies, with different solvent additives, adducts and polarities (drop-on-demand flow injection). Released 2026-01-06.
- **Why it matters:**
  - A deliberate multi-instrument × adduct × energy grid for the same compounds.
  - The same vendor's standards were run on timsTOF in [MSV000101494](#metasci-standards-on-timstof-pro-2), so matching by compound name could give Orbitrap/QTOF/timsTOF triples.
- **How to use:** fit energy mappings and adduct effects across instruments; extend to timsTOF through the MetaSci name match.
- **Notes:**
  - US DOE data; no licence stated on OSTI (the ORNL portal footer says "all rights reserved", probably not the dataset licence). Confirm before attaching.
  - Files not inspected: OSTI rate-limited every download attempt.
  - Mostly common metabolites, likely already in train as structures.

#### CEMBIO oxylipin IIMN library
**Usefulness: Low–Medium (rare test adducts)**
- **Links:** [Zenodo 17176662](https://zenodo.org/records/17176662) (CC BY 4.0, `MSMS_libraries.zip` 5.9 MB). Paper: Anal Chem 2026, doi 10.1021/acs.analchem.5c06084.
- **Contains:**
  - 75 single-standard `[M-H]-` spectra of 74 oxylipins.
  - 313 mixture spectra of 64 oxylipins across 8 ion types: `[M-H]-` 84, `[M+CH3COONa-H]-` 68, **`[M+Cl]-` 52**, `[M+NaNO3-H]-` 51, **`[M-H2O-H]-` 29**, `[M+NO3]-` 23, `[M-2H2O-H]-` 3, `[M-2H+Na]-` 3.
  - Agilent 6546 QTOF, 20 eV, negative mode, with SMILES.
- **Why it matters:** few new molecules (3 of 74), but it covers `[M-H2O-H]-`, the test adduct with only 1 timsTOF spectrum in train, and `[M+Cl]-`, both on a beam-type QTOF.
- **How to use:** adduct modelling; drop entries flagged "Chimeric precursor selection". Verified (both MGFs parsed).

#### Ashwagandha multi-lab annotation dataset
**Usefulness: Low–Medium**
- **Links:** [MSV000089047](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000089047) (Orbitrap QE Plus), MSV000089033 (Waters SYNAPT G2-Si QTOF), MSV000097002 (standards). Paper: Anal Chem 2025, doi 10.1021/acs.analchem.4c05577 (PMC12332825); consensus annotations in SI-03.
- **Contains:**
  - One *Withania somnifera* extract in 12 modes (DDA/DIA, ±) on two instruments.
  - Ten teams annotated it: 142 consensus putative analytes, 13 confirmed with standards.
- **Why it matters:** the same plant natural products (withanolides) on Orbitrap and QTOF. Withaferin A is also a TIMS-Bench timsTOF spike-in.
- **How to use:** extract MS2, then use the consensus annotations as weak labels for cross-instrument natural-product pairs.
- **Notes:** all three MassIVE datasets are CC0 1.0, and their instruments are confirmed (verified on MassIVE). Files not inspected.

#### Pairs already in train (mine, don't download)

| Set (inside train) | Instruments | Scale |
|---|---|---|
| gnps "ToF" (timsTOF) ↔ other libraries | timsTOF vs Orbitrap/QTOF | 4,824 / 1,321 molecules |
| `enveda-np-examples` ↔ riken, gnps, mona, pluskal, massbank | timsTOF vs Orbitrap/QTOF | 250 natural products, 55.6k spectra |
| GNPS WINE-DB-QTOF vs WINE-DB-ORBITRAP | QTOF vs Orbitrap | 177 wine natural products |
| IROA MSMLS across GNPS-MSMLS, PSU-MSMLS, BERKELEY-LAB, BIRMINGHAM | multi-lab Orbitrap/QTOF | about 300–400 metabolites |
| MassBank ISAS_Dortmund | QE HF NCE 20/30/40 vs Agilent 6545 10/20/30 eV | 54 compounds |
| MassBank SMB_Measured, HBM4EU | multi-instrument | 158 and 16 compounds |
| MassBank Bruker QTOF contributors | Athens maXis Impact, BGC Munich maXis plus, BS impact HD, Fiocruz maXis, mFam impact II | hundreds of molecules, 10–60 eV ladders |
| DMIM (Agilent IM-QTOF) | deliberate `[M+H]+`/Na/K/`[M+H-H2O]+` per drug | — |
| Antwerp_Univ (Agilent 6560) | multi-adduct incl. acetate, 5–40 eV | — |
| pluskal_ms2 (MSnLib) | many NCE values per compound, both polarities | 46.8k molecules |
| enveda-180 | 20/40/60 + stepped, both polarities, about 10 adducts | 183k molecules |

### 5.4 Weakly labelled (propagated) spectra

Kaggle excluded these from train because "the labels are inferred rather than measured". Use them at low weight, as candidate structures, or for contrastive pairs.

#### GNPS-SUSPECTLIST
**Usefulness: Medium**
- **Links:** https://external.gnps2.org/gnpslibrary/GNPS-SUSPECTLIST.mgf (381 MB, verified); [Zenodo 8282733](https://zenodo.org/records/8282733) (CC0, verified)
- **Contains:** 87,916 spectra (87,911 in the GNPS2 API) mined from 1,335 datasets (521M spectra) by nearest-neighbour propagation from library hits. Mostly ESI-QTOF. Annotations are of the form "suspect related to X", often with no SMILES.
- **Why it matters:** natural-product analogs (class 2–3 chemistry) observed in real samples.
- **How to use:** delta-mass analog hypotheses as candidate generators, and weak training labels where a structure is given.

#### Multiplex synthesis libraries
**Usefulness: Medium**
- **Links:** `https://external.gnps2.org/gnpslibrary/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{1..4}.mgf` (about 547 MB, 270,891 spectra) and `-ALL-PARTITION-{1..6}` (about 932 MB, 492,331 spectra). Partition 1 is 183 MB. Counts verified via the GNPS2 API; CC0 by GNPS default.
- **Contains:** reverse-metabolomics conjugates (bile-acid amidates, N-acyl amides, fatty-acid and amino-acid conjugates). Orbitrap, positive mode, `[M+H]+`, `[M+H-H2O]+`, NH4, Na. Precursor m/z median 525.
- **Why it matters:** 65–98% of sampled molecules are new, and these are hypothesised mammalian/microbial metabolites, in the test scope. The timsTOF counterpart (GNPS-ION-MOBILITY-LIBRARY) is in train.
- **Caveat:** labels are isomer-ambiguous; only about 35% of entries report 0 isomers.
- **How to use:** keep the 0-isomer entries as down-weighted training pairs, and use structures for the generator corpus.

#### GNPS-IIMN-PROPOGATED
**Usefulness: Low–Medium**
- **Link:** external.gnps2.org/gnpslibrary/GNPS-IIMN-PROPOGATED.mgf (1 MB)
- **Contains:** 538 spectra of other adducts and multimers of library compounds, found by Ion Identity Molecular Networking.
- **Why it matters:** new adducts of known molecules (42 of 42 sampled structures are in train).

#### Other propagated or analog libraries

| Library | Contents | Usefulness |
|---|---|---|
| GNPS-CONJUGATED-METABOLOME (positive ×3, negative) | delta-mass conjugates, no SMILES | Low |
| GNPS-BILE-ACID-MODIFICATIONS, C23–C28 bile-acid MassQL sets (up to 257k spectra), GNPS-MASSQL-BILE-ACID-ISOMER | bile-acid variants | Low–Medium (mammalian natural products) |
| GNPS-DRUG-ANALOG, GNPS-CANDIDATE-CARNITINES-MASSQL, PEG | analogs | Low |
| GNPS-NIST14-MATCHES (27 MB, CC0) | 5,763 public spectra (GNPS docs; 5,597 in the GNPS2 API) annotated against NIST14; explicitly allowed | Medium (structures mostly in train) |
| `ALL_GNPS.mgf` (4.5 GB) vs `ALL_GNPS_NO_PROPOGATED.mgf` (2.2 GB) | the difference is the propagated set | — |
| [Full GNPS library cleaned with matchms, including propagated](https://zenodo.org/records/19217442) (CC0, 4.1 GB, 1.86M spectra) | pre-cleaned union | Medium (convenience) |
| [GNPS living-data dump](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000084314) (30,451 files, 329 GB) and [Zenodo 8282733](https://zenodo.org/records/8282733) `data.zip` (7.9 GB) | repository-wide clustered MS2, library hits, cross-dataset networks | Medium–High (pseudo-labels, same-compound links across studies and instruments) |
| GNPS2 "plant playground" (tasks c9a8a453… positive, d4a60a94… negative) | about 7,900 plant extract files → 281k clusters, 31.7k library hits | Medium (plant pseudo-labels) |
| [ENPKG](https://zenodo.org/records/7824642) (CC BY) | 1,600 plant extracts (MSV000087728) with ISDB/SIRIUS annotations | Medium |
| [RefMetaPlant](https://www.biosino.org/RefMetaDB/) (NAR 2024) | reference metabolomes of 153 plant species on Q-Orbitrap, 25,912 annotated metabolites in `.msr` files; site unreachable during checks (unverified) | Low–Medium (weak plant labels) |
| DreaMS Atlas (in [GeMS](https://huggingface.co/datasets/roman-bushuiev/GeMS)) | 3-NN graph over GeMS-C1 + MoNA + **NIST20** nodes; the repo ships `DreaMS_Atlas/nist20_mona_clean_merged_spectra_dreams_hidden_nist20.hdf5` (508 MB) | Low: **NIST risk**. Use only the GeMS-C1 parts, or ask the host |

### 5.5 Benchmarks and curated ML datasets

These mostly re-package train's sources. Their value is splits, candidate sets, pretraining corpora and checkpoints, not new pairs.

| Dataset | Link | What's useful | New pairs | Usefulness |
|---|---|---|---|---|
| MassSpecGym v1/v1.5 | [HF roman-bushuiev/MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) (MIT) | 231k spectra (`[M+H]+`/Na), MCES-disjoint folds, mass/formula candidate pools, PubChem pools (1M/4M/118M), 2.5M/50M pretraining SMILES with fingerprints, DreaMS/MIST-CF checkpoints | about 0 | Medium (High for molecule sets, see 5.8) |
| MassSpecGymMSn | [HF Jozefov/MassSpecGymMSn](https://huggingface.co/datasets/Jozefov/MassSpecGymMSn) | MSnLib MSn trees with splits | 0 | Low–Medium |
| MassSpecGym v1.5 auxiliary files | [HF MassSpecGym `data/auxiliary`](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) (MIT) | SIRIUS fragmentation trees per spectrum (887 MB: fragment formulas, explained intensity) and a ClassyFire table (23 MB) | 0 (labels only) | Medium (subformula and class supervision) |
| MSnLib v8 MS2 parquet (MassSpecGym layout) | [Zenodo 23494858](https://zenodo.org/records/23494858) (CC BY, 135 MB) | convenience copy of `pluskal_ms2` | 0 | Low |
| MS2LDA MotifDB | [github vdhooftcompmet/MS2LDA](https://github.com/vdhooftcompmet/MS2LDA) `MotifDB/motifDB.json` (MIT, 3.2 MB) | 996 annotated Mass2Motifs incl. natural-product sets (Euphorbia, Rhamnaceae, MIADB indole alkaloids, Streptomyces) | — | Low–Medium (substructure features) |
| Spectraverse 1.0.2 | [Zenodo 19927403](https://zenodo.org/records/19927403) (CC BY) | 488,797 harmonized spectra, 10 folds, candidate JSONs | 472 molecules | Low |
| FragHub (Mar 2026) | [Zenodo 18888110](https://zenodo.org/records/18888110) (CC BY) | 2.1M merged experimental spectra with a PREDICTED flag | small | Low–Medium |
| MIST / CANOPUS NPLIB1 | [Zenodo 8316682](https://zenodo.org/records/8316682) | natural-product benchmark (about 10k `[M+H]+`) | about 0 | Low–Medium (natural-product benchmark) |
| MassFormer public data | [Zenodo 8399738](https://zenodo.org/records/8399738) | CASMI 2016/2022 processed (avoid the NIST file) | CASMI 2022 | High (for the CASMI part) |
| Matchms-cleaned libraries / MS2DeepScore splits | Zenodo 16882111, 13934470, 11566051, 11193898 | cleaned GNPS + MSnLib | 0 | Low |
| Cross-instrument retrieval benchmark | [Zenodo 19368733](https://zenodo.org/records/19368733) (CC BY, 12.7 GB) | GNPS/MoNA/MassBank/MSG/MTBLS1572 split by Orbitrap vs QTOF, plus SimMS-9M simulated | 0 | Low–Medium |
| CSU-MS2 database | [HF Tingxie/CSU-MS2-DB](https://huggingface.co/datasets/Tingxie/CSU-MS2-DB) | simulated spectra | — | Low |
| IBM multimodal spectroscopic dataset | [Zenodo 14770232](https://zenodo.org/records/14770232) (CDLA-Sharing) | 794k USPTO molecules, CFM-ID/ICEBERG/SCARF spectra | — | Low–Medium (wrong chemistry) |
| DeepMet predicted spectra | Zenodo 16813151 / 12999324 | CFM-ID and FraGNNet predictions | — | Low |
| Reproducibility-limits release | ChemRxiv 2026, doi 10.26434/chemrxiv.15008195 (hosting unverified) | outlier and consistency flags for about 1.02M GNPS/MS-DIAL/MoNA spectra | 0 | Low–Medium (label cleaning) |
| DVMSRE, Fiora source data, FlexMS, SpecEmbedding, SEISMiQ | Zenodo 22803905, 14782250; figshare 31144573, 28876751; Zenodo 16438770 | derived from train sources | 0 | Low |
| `mol2ms_enveda` (Evolved 2024 hackathon) | HF ChrisTho/mol2ms_enveda | about 1M spectra, about 400k CFM-ID; README says a proprietary NIST set was used | — | **Probably ineligible** |

### 5.6 Pretrained models

All of these are allowed as external data if their training data excludes NIST and their training code is public.

#### DreaMS
**Usefulness: High**
- **Links:** [Zenodo 10997887](https://zenodo.org/records/10997887) (`ssl_model.ckpt` 1.39 GB, `embedding_model.ckpt` 1.24 GB), [HF roman-bushuiev/DreaMS](https://huggingface.co/roman-bushuiev/DreaMS), code [Zenodo 13843034](https://zenodo.org/records/13843034)
- **Contains:**
  - A transformer pretrained by masked-peak modelling on GeMS-A10 (23.5M MassIVE spectra; positive mode, m/z ≤1000, mostly Orbitrap). Host-approved.
  - `ssl_model` is trained on GeMS-A10 only. `embedding_model` adds a MoNA contrastive fine-tune. NIST20 was used only for evaluation, not training.
  - HF also has `embedding_model_massspecgym.ckpt`.
  - Licences: Zenodo weights CC BY 4.0, HF card MIT, code MIT.
- **Why it matters:** the cheapest way to bring repository-scale unlabelled data into Stage 1.
- **How to use:** initialize the spectrum encoder, then continue pretraining on timsTOF and negative-mode spectra (5.7) before fine-tuning.

#### MIST 2026 release
**Usefulness: High**
- **Link:** [Zenodo 23303289](https://zenodo.org/records/23303289) (MIT, 16 GB)
- **Contains:**
  - MIST fingerprint-prediction checkpoints (MSG and CANOPUS, with and without augmentation).
  - GLACIER checkpoints.
  - 78.45M synthetic GLACIER feature rows from a 4M-molecule set, and 40M CANOPUS synthetic rows.
- **Why it matters:** a pretrained spectrum→fingerprint model (exactly Stage 1 of the proposed design) plus large synthetic augmentation.
- **How to use:** a Stage-1 baseline or initialization; fine-tune on train including timsTOF.
- **Warning:** a known MIST batched-inference bug adds the padding mask as 0/1 instead of −inf. It inflates MassSpecGym top-1 roughly 3× (10.7% → 31.8% at batch 24) and affects DiffMS's MIST checkpoints. Run MIST at batch size 1 or patch the mask before trusting any numbers ([MIST-MolForge README](https://github.com/harrylaucngd/MIST-MolForge)).

#### Other models

| Model | Link | Notes | Usefulness |
|---|---|---|---|
| MIST-CF (formula annotation) | MassSpecGym HF `models/` | predicting the formula first narrows candidates | High |
| ICEBERG 2.1 / GLACIER (MassSpecGym-trained) | [ms-pred](https://github.com/coleygroup/ms-pred) (MIT), Dropbox links in README | forward models; see 5.9 | High |
| DiffMS | [Zenodo 15122968](https://zenodo.org/records/15122968) (MIT) | spectrum→molecule diffusion | Medium |
| FOAM | [Zenodo 18502041](https://zenodo.org/records/18502041) (CC BY) | MSG-trained ICEBERG plus PubChem formula→InChIKey maps | Medium |
| FRIGID | [Zenodo 19685145](https://zenodo.org/records/19685145) (weights **CC BY-NC**; code Apache-2.0) | ICEBERG-guided generation; NC weights are allowed | Medium |
| MS-GPT adapters | HF nielsr/MS-GPT-* (Apache-2.0) | generative | Medium |
| MS2DeepScore 2 (dual-mode) | [Zenodo 13897744](https://zenodo.org/records/13897744) (CC BY) | cross-ion-mode similarity embedding | Medium–Low |
| MS2Query, Spec2Vec, MSBERT | Zenodo 13348638/13348683, 13743629 | similarity models | Low–Medium |
| FIORA (MSnLib-trained default) | [github BAMeScience/fiora](https://github.com/BAMeScience/fiora) (MIT) | forward model; see 5.9 | High–Medium |
| CFM-ID 4 | [bitbucket wishartlab/cfm-id-code](https://bitbucket.org/wishartlab/cfm-id-code) (LGPL-2.1) | METLIN-trained but host-approved | Medium |
| MSNovelist | [Zenodo 5705830](https://zenodo.org/records/5705830) (CC BY-NC) | tied to SIRIUS fingerprints | Low |
| MS-BART (NeurIPS 2025) | [figshare 30393544](https://figshare.com/articles/dataset/MS-BART-Model-Weights-Data/30393544) (weights CC BY, about 416 MB each); [github OpenDFM/MS-BART](https://github.com/OpenDFM/MS-BART) has **no licence** | fingerprint→SELFIES BART pretrained on 4M molecules, plus CANOPUS/MSG fine-tunes; loads with plain `transformers`, so the unlicensed repo code isn't needed | Medium (Stage-2 decoder) |
| JESTR | [github HassounLab/JESTR1](https://github.com/HassounLab/JESTR1) (MIT) | contrastive spectrum–molecule embedding; NPLIB1 and MSG weights (about 20 MB) | Low–Medium (re-ranker) |
| MS2Query 2 prototype / MS2DeepScore v4 dual-mode | [github matchms/ms2query_2](https://github.com/matchms/ms2query_2) (MIT); [Zenodo 19206616](https://zenodo.org/records/19206616), [17826783](https://zenodo.org/records/17826783) (CC BY) | analog search; trained on cleaned GNPS + MSnLib (≈ train) | Low–Medium |
| TTT-MSMS (IBM test-time tuning) | [HF laura-mismetti/ttt-msms](https://huggingface.co/laura-mismetti/ttt-msms) (OpenMDW), [Zenodo 22961942](https://zenodo.org/records/22961942) | pretrained on simulated spectra whose ICEBERG/SCARF simulators may be NIST-trained, so **eligibility is uncertain**; the test-time-tuning idea is reusable | Low–Medium |
| NPClassifier | [github mwang87/NP-Classifier](https://github.com/mwang87/NP-Classifier) (MIT), weights [Zenodo 5068687](https://zenodo.org/records/5068687) | natural-product pathway/superclass/class labels for molecules (auxiliary targets, priors) | Low–Medium |
| msbuddy | [github Philipbear/msbuddy](https://github.com/Philipbear/msbuddy) (Apache-2.0) | formula annotation; its ML model's training libraries may include NIST20, so **eligibility is uncertain** | Low–Medium |
| Kaggle Models hub uploads | `jahidhsn/casmi26-fingerprint-model` (MIT, 121 MB, **no training code or data, so ineligible**); `thivnti/msms-spectral-fingerprint-projector` (247 KB, trained on data its owner declares synthetic; **do not use**); `skarin/dreams` (468 MB TorchScript copy of DreaMS relabelled Apache-2.0; use Zenodo 10997887) | verified | Low |
| **Code excluded (no OSI licence or NC licence):** MolForge (CC BY-NC-SA), MIST-MolForge, MVP, SpectraClassifiers, OMG, CSU-MS2, Mass2SMILES, CLERMS. **Unavailable:** LSM-MS2 (no weights, NIST in reference), Enveda PRISM (no weights), MSFlow (withdrawn) | — | — | — |
| **Not eligible:** NIST-trained ICEBERG/GLACIER/MIST-CF/MassFormer weights; 3DMolMS (CC BY-NC-SA code); GrAFF-MS, RASSP, HDSE-MS (no licence) | — | — | — |

### 5.7 Unlabelled spectra for pretraining and timsTOF adaptation

#### GeMS
**Usefulness: High (pretraining), but not timsTOF**
- **Links:**
  - [HF roman-bushuiev/GeMS](https://huggingface.co/datasets/roman-bushuiev/GeMS) (MIT)
  - A third-party MGF conversion of GeMS-A10 at [Zenodo 20040772](https://zenodo.org/records/20040772): top 128 peaks, SPLASH-deduplicated to 22.0M spectra, polarity not written, MIT, 23.5 GB.
  - Avoid the repo's `DreaMS_Atlas/` NIST20 file.
- **Contains:**

  | Subset | Spectra | Size |
  |---|---|---|
  | GeMS-A | 41,951,922 | 24.4 GB |
  | GeMS-A10 | 23,517,534 | 14.6 GB |
  | GeMS-B | 99,876,649 | 38.9 GB |
  | GeMS-C | about 201M | 10 × 9.3 GB |

  - Random samples of 50k, 500k and 5M spectra are also available.
  - Positive mode only, m/z ≤1000 (A) or ≤1500 (B/C).
  - About 97% Orbitrap in A. **timsTOF is about 0.05–0.15%.**
  - LSH cluster IDs give ready-made near-duplicate pairs.
- **How to use:** masked-peak or contrastive pretraining. You need to add negative-mode and timsTOF data yourself.

#### MassIVE timsTOF natural-product datasets
**Usefulness: High (needs conversion work)**
- **Links:**
  - [MassIVE](https://massive.ucsd.edu/). Search API: `ProteoSAFe/QueryDatasets` with `instrument_resolved_input: timsTOF`.
  - File index: [GNPS2 Dataset Cache](https://datasetcache.gnps2.org).
  - Downloader and vendor→mzML converter: [downloadpublicdata](https://github.com/Wang-Bioinformatics-Lab/downloadpublicdata).
  - Readers: TIMSCONVERT, alphatims, timsrust, opentims, MZmine 3.
- **Contains:** about 105 timsTOF LC-MS metabolomics datasets (about 5.8 TB; 61 GNPS-tagged), mostly raw Bruker `.d` folders. Natural-product examples:
  - **Plants:**
    - *Piper* (MSV000090327: timsTOF fleX, positive mode, CC0, 46 Bruker `.d` TDF runs, 23.3 GB total / 7.31 GB spectrum files [previously listed as 21.7 GB]; 228,167 cleaned, overlap-audited unlabelled spectra from 20 runs are preserved read-only in `build/track3_timstof_ssl_piper/`; MSV000090881; MSV000091523)
    - **MSV000087844 (*Piper* extracts — Orbitrap only, not paired timsTOF):** verified via GNPS2 file listing (2026-12-03, [track3_timstof_ssl](pipeline/results/track3_timstof_ssl/README.md)) to hold 75 files (6.36 GB: 19 Orbitrap `.raw`, 28 `.mzML` under "LCMS data Orbitrap", 4 `.mgf`) with no Bruker `.d` folder and no timsTOF file; the timsTOF fleX half of the same study is likely MSV000090327 (pairing requires matching sample names across sets)
    - *Riccia* liverworts (MSV000089284)
    - **herbarium and garden plant extracts (MSV000102724, 58.4 GB across 141 Bruker `.d` runs [previously listed as 54 GB], positive mode only — Bruker BAF format, no open reader):** verified (2026-12-03) that every run is in Bruker's proprietary `analysis.baf` format rather than TDF/miniTDF, so open readers such as `timsrust` cannot parse it
    - *Trifolium* (MSV000094570), *Arabidopsis* (MSV000096203), grape must (MSV000099152)
  - **Microbes:**
    - *Streptomyces* (MSV000101043)
    - *Trichoderma* (MSV000095813, MSV000098886)
    - *Penicillium* (MSV000088153, MSV000090668)
    - cheese-rind fungi and bacteria (MSV000091358/60, 091440/41, 097837)
    - *P. aeruginosa* (MSV000089869)
    - dinoflagellates (MSV000095361)
    - *Saccharomonospora* (MSV000101323/458)
  - **Cross-instrument:**
    - spironolactone (MSV000094621)
    - wastewater on timsTOF + Agilent 6530 (MSV000100240/352)
    - ReFRAME synthetic drug-repurposing library (not natural products) on Q Exactive (MSV000092822/93469) and timsTOF (MSV000098263: 751 TDF runs, 51.5 GB, CC0; raw source of the train file's GNPS timsTOF spectra)
- **Why it matters:** the only sizeable source of timsTOF natural-product spectra (both polarities), which is what the test looks like.
- **How to use:** convert TDF `.d` folders (e.g., MSV000090327) to centroided MS2 with an open reader such as `timsrust`, apply train-like filtering, then continue DreaMS-style pretraining or adversarial/contrastive instrument adaptation. Do not treat MSV000087844 alone as paired positives (it holds Orbitrap files only; pairing would require matching sample names against MSV000090327).
- **Notes:**
  - Licences verified as CC0 1.0 for MSV000087844, 090327, 102724, 098263, 092822, 093469, 099369 and 084314. MSV000098518 is CC BY 4.0. Others are unchecked; check each before use.
  - File-list audit (2026-12-03, [track3_timstof_ssl](pipeline/results/track3_timstof_ssl/README.md) and [phase0_listing.json](pipeline/results/track3_timstof_ssl/phase0_listing.json)): of the four audited CC0 sets (MSV000087844, MSV000090327, MSV000102724, MSV000098263), only MSV000090327 is usable as unlabelled timsTOF natural-product data via open readers.
  - I could not count MS2 per dataset (FTP blocked from the sandbox).

#### MetaboLights timsTOF studies
**Usefulness: High (easiest timsTOF natural-product corpus)**
- **Link:** API `https://www.ebi.ac.uk/metabolights/ws/studies`; files under `ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLSxxxx/FILES/`
- **Contains:** about 26 timsTOF studies. Bryophyte and plant studies on timsTOF Pro, both polarities, **with mzML already converted**:

  | Study | mzML files | Notes |
  |---|---|---|
  | MTBLS2239 | 96 | *Riccia*, verified; about 512k MS2 per ReDU; includes MGF/MSP |
  | MTBLS3563 | 72 | *Radula* bibenzyls; about 112k MS2 |
  | MTBLS6740 | 114 | *Radula complanata* |
  | MTBLS4668 | 45 | *Riccia*; includes MGF/MSP |
  | MTBLS8905 | 120 | poplar with fungal endophyte |
  | MTBLS11792 | 240 | *Plantago lanceolata* |

  - In total 687 mzML files (verified). MS2 counts are verified only for MTBLS2239 (512,254) and MTBLS3563 (111,845); the total is roughly 1–3.7M (estimate).
- **How to use:** the quickest timsTOF natural-product pretraining set.
- **Licence:** all of these studies are under the **EMBL-EBI Terms of Use** (free public access, not a CC licence). This should qualify as "freely and publicly available", but confirm with the host before relying on it for a prize submission.

#### Other repositories

| Source | Link | Notes | Usefulness |
|---|---|---|---|
| ReDU / Pan-ReDU | https://redu.gnps2.org (dump 941 MB) | 1.13M files with harmonized metadata; only 2,863 timsTOF files; use to select natural-product files | Medium (selection tool) |
| MASST family (fastMASST, microbeMASST, plantMASST, foodMASST, tissueMASST) | https://fasst.gnps2.org; metadata at github robinschmid/microbe_masst | query-only indexes (no bulk download); plantMASST covers 19k extracts and 2.8k species | Medium (offline queries to find public repeats of natural-product spectra) |
| Metabolomics Workbench | REST API | timsTOF in about 83 analyses, mostly plasma | Low |
| DDBJ MetaboBank | its search API | 116 public studies, no libraries; MTBKS217–222 are MS-DIAL 4 lipidome-atlas raw data incl. ion mobility | Low |
| Food Metabolome Repository and sister sites (Kazusa, Japan) | http://metabolites.in/foods/ | 222 foods, about 286k MS2 / 84k MS3 peaks, ion-trap CID on LTQ-FT, mass-match annotation only; "All rights reserved" | Low |
| `novogaia/massive-v2` (Hugging Face) | huggingface.co/datasets/novogaia/massive-v2 | grouped HDF5 for about 3,300 MassIVE datasets, about 1.58B MS2 rows with instrument names (GeMS-like superset); licence "other"; contents not sampled | Low–Medium (possible larger or timsTOF-filterable pretraining corpus) |
| `wchen99998/gnps-multi-ce-raw` (Hugging Face) | huggingface.co/datasets/wchen99998/gnps-multi-ce-raw | 2,734 mzML files from about 45 MassIVE datasets with collision-energy ladders or stepped NCE (e.g. 14 phenolic standards, CID 10–40 / HCD 30–130); no licence card; the same uploader also publishes a NIST-derived set, so use the MassIVE originals | Low–Medium (unlabelled same-precursor energy pairs) |
| PRIDE / Panorama | — | proteomics | Low |

### 5.8 Structure databases: candidate pools and generator corpora

The organizers name PubChem and COCONUT as the class-2 pools. All structures should be collapsed to the first InChIKey block after tautomer canonicalization, to match the metric.

#### COCONUT 2.0
**Usefulness: High**
- **Link:** https://coconut.naturalproducts.net/download (files at `coconut.s3.uni-jena.de/prod/downloads/2026-10/`): lite CSV zip 199 MB, full CSV 248 MB, 2D SDF 777 MB.
- **Contains:**
  - 738,795 natural products from 71 collections and 73k organisms, with natural-product-likeness and class columns.
  - 95% fall in 157–1,159 Da. It absorbs LOTUS, NPASS, NPAtlas, UNPD, SuperNatural and the regional databases.
- **How to use:** the main natural-product retrieval pool; generator fine-tuning corpus; class and organism priors.
- **Notes:** CC0. Verified.

#### PubChem
**Usefulness: High**
- **Link:** https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/
  - `CID-Mass.gz` 1.39 GB (CID, formula, monoisotopic mass)
  - `CID-SMILES.gz` 1.49 GB
  - `CID-InChI-Key.gz` 7.38 GB
  - `CID-Patent.gz` 9.5 GB, `CID-PMID.gz`
  - Substance `SID-Map.gz` 3.61 GB, for per-depositor subsets
  - Sizes are decimal GB, verified 2026-10-20.
- **Contains:** 124.9M compounds, 120M of them in 157–1,159 Da. All class-1 and class-2 test molecules (except COCONUT-only ones) are in it by definition.
- **How to use:**
  - Retrieval pool after filtering by mass or formula, ideally restricted to a natural-product-relevant subset (below), since 120M candidates is too many to score in 9 hours.
  - Patent and PubMed counts as a popularity prior.
- **Notes:** no restrictions. Verified.

#### Natural-product and metabolite priors and pools

| Database | Link | Size / licence | Use | Usefulness |
|---|---|---|---|---|
| PubChem taxonomy2cid | [FTP](https://ftp.ncbi.nlm.nih.gov/pubchem/Target/taxonomy2cid.tsv.gz) (56 MB) | about 3.2M taxon–CID rows from LOTUS, NPASS, FooDB, NPAtlas, KNApSAcK, NORMAN | organism-aware natural-product pool and prior | High |
| PubChemLite for Exposomics | [Zenodo 22953038](https://zenodo.org/records/22953038) (CC BY 4.0, v3.3.0, 2026-09-25, 200 MB) | about 530–640k entries (sample estimate) with PubMed/patent counts | compact high-prior pool | High |
| LOTUS | [Zenodo 19360665](https://zenodo.org/records/19360665) (CC BY); fresher Wikidata SMILES snapshot of 2026-10-19 at [Zenodo 23478723](https://zenodo.org/records/23478723) (8.5 MB) | 674k structure–organism–reference triples | taxonomy prior, high-confidence natural products | High |
| ChEBI | [EBI FTP](https://ftp.ebi.ac.uk/pub/databases/chebi/) (CC BY) | 202,875 structures (179k in mass range) | metabolite pool, generator corpus | High |
| NORMAN SusDat | [Zenodo 15741861](https://zenodo.org/records/15741861) (CC BY) | 108,671 InChIKeys; **contains 217 of the 250 `enveda-np-examples`** | prior / pool | Medium–High |
| HMDB 5.0 | https://hmdb.ca/downloads (CC BY-NC 4.0, host-allowed; scripted access blocked, so use HMDB CIDs from PubChem) | about 221k metabolites | mammalian metabolite pool | Medium–High |
| LIPID MAPS LMSD | [lipidmaps.org](https://www.lipidmaps.org/databases/lmsd/download) (CC0 TSV) | 50,782 lipids | lipid pool | Medium |
| NP-MRD | [np-mrd.org/downloads](https://np-mrd.org/downloads) (CC BY-NC) | 281,859 natural products | top up COCONUT | Medium |
| NPASS-2026 | [bidd.group/NPASS](https://bidd.group/NPASS/downloadnpass.html) (no licence or terms stated) | 204,023 natural products with species | species and activity priors | Medium |
| NP Atlas 3.0 | [npatlas.org](https://www.npatlas.org/download) (CC BY-NC) | 36.5k microbial natural products | microbial prior | Medium |
| MIBiG 4.0 | mibig.secondarymetabolites.org (CC BY) | 4.4k cluster-linked compounds | high-quality microbial natural products | Low–Medium |
| MINE 1.0/2.0 | `tyo-nu/MINE-Database` (`@ 25acc1c8`, MIT; `metacyc_generalized_rules.tsv` + `metacyc_coreactants.tsv` generalized SMARTS operators & cofactors, zero spectra, zero NIST; ruling recorded 2026-12-03, [track2_pickaxe_enzymatic](pipeline/results/track2_pickaxe_enzymatic/README.md)) | predicted enzyme products, 93% not in PubChem | class-3 hypotheses | Medium |
| SMSD (Saponins Mass Spectrometry Database) | http://47.92.73.208 (GraphQL API on port 4000; no licence stated) | 3,658 saponin structures (91% not in train) with multi-adduct precursor values and mostly rule-generated fragment lists without intensities | saponin candidate pool, glycoside sugar-loss rules (not usable as spectra) | Low–Medium |
| 67M natural-product-like generated library | [figshare c.6482266](https://doi.org/10.6084/m9.figshare.c.6482266) (CC0, 5–59 GB) | 67M generated natural-product-like SMILES | class-3 generator pretraining (re-rank candidates) | Medium–High |
| EPA CompTox/DSSTox | [doi 10.23645/epacomptox.5588566](https://doi.org/10.23645/epacomptox.5588566) (CC0) | about 1.2M substances | exposome pool | Medium |
| FooDB | foodb.ca (CC BY-NC; via taxonomy2cid) | 70,926 food compounds | food-derived natural products | Medium |
| Wikidata compounds | query.wikidata.org (CC0) | about 1.05M CIDs | pool | Medium |
| SwissLipids | swisslipids.org (CC BY) | about 779k enumerated lipids | lipid enumeration | Low–Medium |
| ChEMBL 37 | [EBI FTP](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/) (CC BY-SA) | 2.92M compounds | generator corpus | Medium |
| UNPD, SuperNatural 3.0, KNApSAcK, CMAUP, TCM databases, StreptomeDB, CMNPD, IMPPAT | various | all largely inside COCONUT | — | Low |
| KEGG, MetaCyc, DrugBank full, Dictionary of Natural Products | licensed or paid | use their PubChem CIDs instead | — | Ineligible directly |

#### Generator corpora (fingerprint→SMILES pretraining)

| Corpus | Link | Notes | Usefulness |
|---|---|---|---|
| **MassSpecGym molecule sets and candidate pools** | [HF MassSpecGym `data/molecules`](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/main/data/molecules) (MIT) | 4M MCES-disjoint set; **MSG 1.5 pretraining sets of 2.5M (707 MB) and 50M (16.6 GB) with tokenized SMILES + fingerprints**; 118M PubChem pool (11.4 GB) with InChIKey/formula/mass | High |
| **MS-GPT pretraining 100M** | [HF nielsr/MS-GPT-Pretraining-100M](https://huggingface.co/datasets/nielsr/MS-GPT-Pretraining-100M) (Apache-2.0, 21 GB) | 100M molecules with fingerprints | Medium–High |
| `harrylau/ms-gpt-18` | [HF harrylau/ms-gpt-18](https://huggingface.co/datasets/harrylau/ms-gpt-18) (licence "other": upstream terms apply; 124 GB in total) | ready-made decoder pretraining corpora from "MassSpecGym in the Wild": 2.5M scale (the DiffMS recipe, DSSTox + HMDB + COCONUT + MOSES, about 708 MB per file) and 10M/50M scales (ZINC20/UniChem). Tokenized SMILES + active bits of a 4,096-bit Morgan fingerprint. Six variants per scale excluding MassSpecGym test molecules; ignore the `include_*` variants. 96% in the test mass range, about 2% in train. | Medium |
| DiffMS recipe | DSSTox + HMDB + COCONUT + MOSES (2.8M) | now distributed via `harrylau/ms-gpt-18`; otherwise rebuild | Medium |
| SAFE-GPT corpus | Apache-2.0 | about 1.17B molecules (ZINC + UniChem) | Medium |
| MOSES, GuacaMol, ZINC-250k | — | drug-like, narrow mass range | Low |

#### Screening and vendor catalogs (enveda-180-like chemistry)

These matter for the "synthetic molecules plausibly occurring in nature" part and for enveda-style validation, not for the natural-product core.
- **Best route:** PubChem depositor subsets (`SID-Map.gz`): Enamine 5.2M, MolPort 6.9M, Mcule 5.9M, ChemBridge 1.9M, ChemDiv 1.6M, and others. Enveda-180 is about 98% Enamine-deposited.
- **Free catalogs:**
  - Mcule in-stock (7.1M, no redistribution)
  - MolPort in-stock (HF `molport/In-stock-Database`, CC BY-NC)
  - eMolecules free download
  - **AnalytiCon MEGx/NATx/MACROx** (natural products and natural-product-inspired; the source of CASMI 2022's natural products; Medium–High)
  - Otava
- **Probably ineligible:** direct Enamine REAL/HLL downloads (login; ToU bans ML use); Hugging Face mirrors of Enamine and ZINC (licence conflicts).

### 5.9 Simulated spectra and forward models

Evidence summary:
- Training only on simulated spectra transfers poorly to real ones (0–9% top-1).
- Simulated pretraining followed by real fine-tuning roughly doubles natural-product top-1 in several 2025–26 papers (CoRe-Gen: NPLIB1 11.5%→21.5%).
- Forward-model re-ranking adds 2–5 points of top-1 (FRIGID).
- Simulators must exclude validation molecules, or scores inflate by about 14 points (MassSpecGym in the Wild).

No public small-molecule forward model is trained on timsTOF, and each covers only 2 of the 10 test adducts out of the box. **Retraining one on train is the key step.**

#### ISDB (In Silico Spectral Database of natural products)
**Usefulness: High**
- **Link:** [Zenodo 14887271](https://zenodo.org/records/14887271) (CC BY 4.0, 48.9 GB, verified)
  - `isdb_lotus_{pos,neg}_energySum.mgf` 0.94 / 0.72 GB
  - `isdb_wikidata_{pos,neg}_energyAll.mgf` 15.9 / 12.5 GB
- **Contains:** CFM-ID 4.4.7 predictions for 1,002,894 (positive) and 960,008 (negative) Wikidata/LOTUS structures, `[M+H]+` and `[M-H]-`, at 10/20/40 eV plus a summed spectrum. Failed one-peak predictions need filtering.
- **How to use:** spectrum-based re-ranking of natural-product candidates for class 2. The LOTUS energy-summed files (0.94 / 0.72 GB) fit easily as a Kaggle dataset. Wikidata energy-summed files (4.4 / 3.4 GB) are also available.
- **Notes:**
  - CFM-ID quality (median cosine about 0.4–0.7).
  - A Kaggle index exists: `n10705013/casmi26-isdb-predicted-index` (CC BY 4.0, 1.37 GB, 2.26M spectra in a single pickle; load only in a sandbox).

#### ICEBERG PubChem atlas
**Usefulness: High (selective pulls only)**
- **Link:** https://iceberg-ms.mit.edu/. Per-formula MGF: `/download_mgf?formula=C15H10O6[&adduct=[M-H]-]`, no login. Bulk WebDAV needs a login.
- **Contains:** 91.4M PubChem structures (NIST'23 structures excluded); `[M+H]+` and `[M-H]-`; about 20 energies each; top-100 annotated peaks; "Orbitrap"-style output.
- **How to use:** offline, pull formula files for the natural-product candidate set (COCONUT/LOTUS-filtered), compress, and attach. Also usable as a teacher for your own simulator.
- **Notes:** host-approved, provided the subset used and the generating code are shipped together. About 3.7 TB per polarity in total. No licence stated. The atlas model is likely NIST-trained (inferred), so document provenance.

#### ms-pred (ICEBERG 2.0, GLACIER, MARASON, SCARF)
**Usefulness: High**
- **Link:** https://github.com/coleygroup/ms-pred (MIT)
- **Contains:** fragment-DAG forward models conditioned on collision energy and adduct. **The adduct vocabulary covers 9 of the 10 test adducts** (formate missing). MassSpecGym-trained weights are free and host-approved; NIST weights are ineligible.
- **How to use:**
  1. Retrain on train with eV energies, all adducts, and an instrument token.
  2. Domain-fine-tune on timsTOF (enveda-180 + gnps "ToF" + `enveda-np-examples`).
  3. Use it to re-rank PubChem/COCONUT candidates per spectrum and to synthesize timsTOF-like spectra for natural products that have no spectra.
- **Notes:** training needs about 2 × 24 GB GPUs. Inference about 0.6 s per spectrum on CPU, much faster on GPU.

#### FIORA
**Usefulness: High–Medium**
- **Link:** https://github.com/BAMeScience/fiora (MIT)
- **Contains:** a GNN over single bond breaks, with instrument and collision energy (0–100 eV) as covariates; `[M+H]+`/`[M-H]-`. The default weights are MSnLib-trained.
- **Why it matters:** about 0.03 s per spectrum on GPU, so in-notebook re-ranking of about 300k candidates takes about 2.5 GPU-hours.
- **How to use:** retrain with timsTOF and more adducts.

#### Other simulated libraries and tools

| Item | Link | Notes | Usefulness |
|---|---|---|---|
| FragHub in-silico split | [Zenodo 17235587](https://zenodo.org/records/17235587) (CC BY, 4.8 + 4.4 GB) | 5.4M spectra, mostly ISDB energySum + LipidBlast; some experimental records mislabelled as predicted | Medium |
| MoNA in-silico (LipidBlast 2022, LipidBlast, FAHFA, PFAS) | [MoNA downloads](https://mona.fiehnlab.ucdavis.edu/downloads) (CC BY, 574 MB) | 1.84M rule-based lipid spectra incl. formate/acetate adducts | Medium–Low (lipids only) |
| MS-DIAL lipid atlas | systemsomicslab.github.io/compms | same as LipidBlast 2022 | Low–Medium |
| HMDB predicted MS/MS | hmdb.ca (CC BY-NC; blocked for scripts) | about 207k CFM-ID spectra, 10/20/40 V | Medium–Low |
| MetaboAnalyst MS2ID | metaboanalyst.ca | aggregations + MINE predictions; server ignores range requests | Low–Medium |
| Corning AI4Sci MSG retrieval | [HF Corning/ai4sci-massspecgym-retrieval](https://huggingface.co/datasets/Corning/ai4sci-massspecgym-retrieval) (MIT, 38 GB) | 2.33M test-clean ICEBERG simulations | Low–Medium |
| MIST vFRIGID synthetic data | [Zenodo 20671842](https://zenodo.org/records/20671842) (MIT, 11 GB) | augmentation spectra | Medium |
| EPA CompTox CFM-ID | epa.figshare 7776212 (CC0, 27 GB) | about 700k environmental chemicals, old CFM-ID | Low |
| NPS-MS / DarkNPS | doi 10.1021/acs.analchem.3c02413 | psychoactive substances; no bulk download | Low |
| CFM-ID 4 | bitbucket wishartlab (LGPL-2.1) | `[M+H]+`/`[M-H]-` only; 3–5 s per spectrum on CPU | Medium (ISDB already provides its natural-product output) |
| MassFormer, FraGNNet | github Roestlab/massformer (BSD-2), FraGNNet/fragnnet (BSD-2) | retrain on train | Low–Medium |
| MetFrag, MS-FINDER, MAGMa+ | — | combinatorial scorers as re-ranking features | Medium |
| QCxMS / QCxMS2 | grimme-lab | EI, hours per molecule | Low |
| **Excluded:** 3DMolMS (CC BY-NC-SA code), GrAFF-MS / RASSP / HDSE-MS (no licence), NIST-trained weights | — | — | — |

### 5.10 Competitor uploads on Kaggle

About 270 public Kaggle datasets match "casmi" or "enveda". The notable ones below were all verified to exist through the Kaggle API (owner, licence, size, contents). None names or bundles NIST, METLIN or mzCloud data.

| Dataset | Licence · size | Contents and notes |
|---|---|---|
| `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` | Other · 47 MB | 5-fold identity- and scaffold-disjoint folds for 277,566 structures |
| `kitopl/casmi-2026-scoring-keys-and-contamination-map` | CC0 · 7.9 MB | InChIKey14 map, which libraries contain each structure, `enveda-np-examples` contamination |
| `kitopl/casmi-2026-candidate-pool-fingerprints` | CC0 · 66 MB | 706,006 structures (COCONUT + train); its card claims "about 16% of test has a reference spectrum", with no stated basis |
| `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | Other · 175 MB | cached candidates and scores for the 250 natural-product examples |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | Other (non-commercial, NPAtlas) · 82 MB | 153,964 natural products with organisms; also bundles 1,384 CC0/CC BY reference spectra |
| `prvsiyan/coconut-casmi26-candidates` | CC BY-NC-SA · 148 MB | 436,389 structures; contains a pickle |
| `prvsiyan/pubchem-popularity-counts` | CC0 · 923 MB (2.9 GB unpacked) | 105.9M InChIKey14 popularity counts |
| `prvsiyan/chebi-lipidmaps-casmi26` | CC BY-NC-SA · 18 MB | 62,744 candidates; pickle |
| `ahmedberatozer/casmi26-iceberg`, `seyitkaangunes/casmi26-glacier` | Other · 64 / 165 MB | MassSpecGym-trained ICEBERG 2.1 / GLACIER weights (not NIST) |
| `prvsiyan/casmi26-forward-reference-stack` | Other · 3.79 GB | ms-pred + MSG checkpoints ("not the NIST'23 weights") + 3.3 GB of CUDA wheels |
| `charwisreno/mist-cf-offline-bundle` | **CC0 label is misleading** · 5.06 GB | NPLIB1 MIST-CF weights (CC BY 4.0) + SIRIUS (likely AGPL) |
| `ahmedberatozer/casmi26-fiora-os-v1` | Other · 65 MB | FIORA OS trained on MSnLib v7 only |
| `kvswim/frigidckpts-casmi26` | **"Unknown"** · 2.65 GB | FRIGID weights from Zenodo 19685145; drops the upstream CC BY-NC |
| `origo0/enveda-fraghub-march-2026` | CC BY 4.0 · 978 MB | FragHub 1.4.2 LC MSPs (about 2.09M spectra) |
| `oleksandrbilochenko/casmi26-external-reference-data-r01` | Other · 2.37 GB | mostly a full PubChem mass/SMILES index (124.6M) + COCONUT + 40k licence-filtered MassBank records |
| `takumuhata/casmi26-extlib` | CC0 · 78 MB | "GNPS+MassBank+MoNA merged", no provenance |
| `n10705013/casmi26-isdb-predicted-index` | CC BY 4.0 · 1.37 GB | 2.26M ISDB spectra in one pickle |

These save time, but under the host rulings, third-party artifacts are allowed only if their generating code and permitted source data are available. Several ship Python pickles, which can execute code when loaded, so load them only in a sandbox. Prefer rebuilding from the original sources and use these as cross-checks.

### 5.11 Already in train (do not re-download)

Sampled overlap was 95–100% for each of these:
- GNPS non-propagated libraries: all about 101, including NIH-NP rounds, BMDMS-NP, MIADB, IQAMDB, ELIXDB/LDB lichens, Xanthones, PhenolicsDB, LEAFBOT, Sumner, UM-NPDC, Xenorhabdus, CMMC, Wine DB, BILELIB19, Berkeley Lab, PNNL lipids, DMIM, MCE-DRUG, WFSR, GNPS-ION-MOBILITY and REFRAME-DRUG-CCS.
- MoNA experimental tags (except the natural-product sets in 5.3).
- MassBank up to 2025.10.
- MS-DIAL MSP kit VS19 and its "other MSP" bundle (PlaSMA, BMDMS-NP, FiehnHILIC, KI-GIAR, Pathogen Box).
- MSnLib v8 (MS2).
- Spectraverse.
- MassSpecGym spectra.
- HMDB experimental.
- RECETOX ESI+.
- Drug Plus.
- CASMI 2016.
- KP337 reference library (GNPS-SAM-SIK-KANG-LEGACY-LIBRARY, 216 structures, all in train).
- PASL (79 of 79 molecules in train).
- WFSR food toxicants.
- CMMC-FOOD-BIOMARKERS (1 of 173 molecules new).
- BfG Collective Spectral Library ([Zenodo 23097752](https://zenodo.org/records/23097752), v26.3; 0 of 241 sampled molecules new; matches MassBank's BfG records).
- MassBank Japan (massbank.jp, release 2026.03; every contributor also appears in MassBank EU).
- MS-DIAL BioMSMS-PlaSMA (all but 4 of 1,344 structure-keyed spectra in train).
- SIRIUS 6 downloadable library (built from GNPS, MassBank and MSnLib).
- "Open MS reference library" (Zenodo 21257249, a GNPS/MoNA/MassBank/MS-DIAL repack).
- 11 further GNPS2 libraries sampled during the saturation check (0–11% new each).
- GNPS Drug Library (Zenodo 17232042).
- Enveda-180.

The exceptions worth taking are listed in 5.1–5.4.

### 5.12 Ineligible or restricted

| Library | Why |
|---|---|
| NIST 20/23/26 MS/MS (3.2M spectra, 68.6k compounds in NIST 26) and anything derived from it | banned by name |
| Free NIST libraries (EPA Starter, ARUS) | unclear under the NIST ban; ask first |
| METLIN / METLIN Gen2 | paid; EULA bans scraping and redistribution; host-named |
| mzCloud / mzVault | no download allowed |
| Wiley MSforID, Maurer LC-HR-MS/MS | paid |
| Bruker MetaboBASE / HMDB library / Sumner plant library / TargetScreener | vendor, paid (free subsets: MoNA MetaboBASE, GNPS SUMNER) |
| Agilent PCDLs, SCIEX (incl. its 1,013-compound TCM natural-product library), Waters UNIFI, Shimadzu | vendor, paid |
| WUR Mass Spectral Library ([Zenodo 20552933](https://zenodo.org/records/20552933)) | restricted access, no redistribution |
| Dictionary of Natural Products, Reaxys, SciFinder, AntiBase, MarinLit | paid |
| SIRIUS CSI:FingerID/CANOPUS web services | need internet and an account |
| `mol2ms_enveda_machine_v2`, `wchen99998/msms_nist_disjoint_probe_retrieval_*` | contain NIST material |
| **tidymass/metid `orbitrap_database0.0.3`** (8,360 compounds, 23,227 spectra) | its embedded metadata says `Source: NIST` even though the vignette says MassBank. Any pipeline loading metid's default libraries pulls NIST data. Use only the Snyder libraries from metid. |
| SCIEX "Accurate Mass E&L Open Access" library | free but a vendor library (banned) and not natural products |
| MetDNA zhuMetLib | removed from the package for copyright reasons |

### 5.13 Ion mobility (CCS) and retention time

**Usefulness: Low.** The test has no CCS or RT columns. These could only feed auxiliary training targets.

| Source | Notes |
|---|---|
| METLIN-CCS | 27,633 standards, about 185k CCS values on timsTOF Pro; free CSV |
| METLIN SMRT | 80k retention times, Apache-2.0 |
| Enveda-180 CCS/RT | in the Zenodo release |
| AllCCS, CCSbase/C3SDB, Unified CCS Compendium ([Zenodo 6860818](https://zenodo.org/records/6860818)), LipidCCS, Baker DTIMS, PFAS multidimensional ([Zenodo 14341321](https://zenodo.org/records/14341321)), Antwerp CCS ([Zenodo 4704648](https://zenodo.org/records/4704648)) | — |
| Schroeder 2020 plant CCS | 146 natural products |
| Baker Lab oxylipin LC-DTIMS-CID library ([Zenodo 21035099](https://zenodo.org/records/21035099), MSV000102595; CC BY) | Skyline transition list for 404 oxylipins: RT, CCS and one product ion each, no full spectra |
| RepoRT ([github michaelwitting/RepoRT](https://github.com/michaelwitting/RepoRT), CC BY-SA) | retention-time repository |

---

## 6. How to incorporate external data

### 6.1 Ingestion and deduplication

1. **Normalize structures exactly like the metric:** RDKit tautomer canonicalization (pin RDKit 2026.03.3), then first InChIKey block. All dedup, splits and pool lookups use this key.
2. **Deduplicate spectra against train.** Kaggle removed exact duplicates, but re-released libraries overlap heavily. Use spectrum ID where available (GNPS CCMSLIB, MassBank accession); otherwise use peak-set similarity (≥0.9 Jaccard or cosine treated as a duplicate).
3. **Check label quality:**
   - Recompute the precursor ppm error from structure plus adduct, and drop anything above about 10 ppm.
   - Drop deuterated standards.
   - For multiplex/propagated sets, keep only unambiguous entries.
4. **Harmonize peaks to the test's preprocessing:** remove peaks above precursor + 2 Da, apply the same intensity floor and top-N, and sqrt intensities. timsTOF spectra here have about 140 peaks against 10–50 for most libraries, so match noise floors before any transfer.
5. **Normalize collision energy to eV:**
   - NCE→eV with train's formula (NCE × m/z / 500), refined with fitted mappings (6.3).
   - Keep the raw value plus a unit flag.
   - Represent merged spectra as energy lists.
6. **Add an instrument-family field:** timsTOF (incl. gnps "ToF"), other Bruker QTOF, other QTOF / ZenoTOF, Orbitrap HCD, ion trap / QqQ. Drop or down-weight ion trap, QqQ, EAD and UVPD.

### 6.2 Where each kind of data goes (relative to `proposed_Design.md`)

| Pipeline component | Data |
|---|---|
| **Class-1 library matching** (spectral search over everything public) | train + 5.1 + 5.3 + GNPS propagated (down-weighted). Index all of it offline and attach. |
| **Stage 1: spectrum→fingerprint** | Initialize from DreaMS or MIST. Continue pretraining on timsTOF natural-product spectra (5.7). Fine-tune on train + 5.1/5.3 pairs with instrument, energy and adduct tokens. Optionally use MIST synthetic rows. |
| **Stage 2: fingerprint→SMILES** | Pretrain on the MassSpecGym 2.5M/50M sets or MS-GPT 100M. Fine-tune on COCONUT + LOTUS + ChEBI + the 67M natural-product-like set. |
| **Class-2 retrieval** | COCONUT + natural-product-filtered PubChem (taxonomy2cid, PubChemLite, ChEBI, HMDB CIDs, NORMAN), filtered by formula or mass, ranked by fingerprint similarity plus priors (patent/PubMed counts, organism links). |
| **Spectrum re-ranking** | ISDB / selected ICEBERG atlas spectra, and your own forward model retrained on train including timsTOF. |
| **Validation** | Split by structure across all sources. Hold out: `enveda-np-examples` (by structure), TIMS-Bench plant spike-ins (timsTOF, natural products), CASMI 2022 (natural products, mixtures), and CASMI 2017 challenges 1–45. |

### 6.3 Instrument and adduct correction

1. **Instrument and energy tokens.** Feed instrument family, energy (eV list) and adduct into every model, and train on all instruments, so the model learns the differences rather than averaging them out.
2. **Fit energy mappings from data.** For each instrument family, find the energy whose spectra best match timsTOF at 20/40/60/80 eV, using the pairs in 5.3 (REFRAME Orbitrap↔timsTOF, `enveda-np-examples`↔train, MultiMS2, VF-NPL, WINE-DB).
   - Prior expectations: QqTOF 20–50 eV ≈ Orbitrap NCE 30–60 ([Oberacher & Schymanski 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6359582/)); HCD a few eV below QTOF CID gives near-identical spectra (Szabó 2021).
   - My cosine analysis (section 2) shows a matched energy is worth more than a matched instrument.
3. **Synthesize merged-energy spectra.** enveda-180 has single and stepped energies for the same molecule and adduct. Learn stepped = f(singles) there, then apply it to external multi-energy data (MultiMS2, VF-NPL, MassBank ladders) to create test-like `[20,40,60,80]` and `20;50` inputs.
4. **Translator.** Train an Orbitrap/QTOF→timsTOF spectrum translator on paired data. Validate on held-out `enveda-np-examples` and TIMS-Bench plant spike-ins. Use it to convert the 528k MSnLib and GNPS Orbitrap spectra into timsTOF-like training data.
5. **Instrument-invariant embeddings.** Use contrastive training that pulls together the same (molecule, adduct) across instruments, and the same molecule across adducts and polarities ([MS2DeepScore 2](https://www.biorxiv.org/content/10.1101/2024.03.25.586580) does this across ion modes).
6. **Adducts.**
   - Model sodium and potassium adducts separately; they transfer worst across instruments.
   - Use the VF-NPL adduct grid, CASMI 2022 and the GNPS timsTOF water-loss spectra.
   - Pool all of a molecule's spectra (energies, adducts, polarities) into one prediction, since the metric is per molecule.
7. **Forward model as translator.** A timsTOF-fine-tuned forward model (ms-pred / FIORA) generates timsTOF-like spectra for any candidate structure, which covers class 2 without real spectra.

### 6.4 Leakage and weighting

- **Split everything by structure.** Simulators, generator corpora and candidate pools must not contain validation molecules, or validation scores inflate (by about 14 points in the "MassSpecGym in the Wild" study).
- **Weight by closeness to the test:** timsTOF natural products > beam-type QTOF natural products > Orbitrap natural products > drug-like data > propagated labels > simulated spectra.
- **Prefer a slightly older snapshot** of public libraries only if you suspect test molecules were taken from recent public deposits. The organizers define class 1 as "in public spectral libraries", so using the newest public data is legitimate and helpful.

### 6.5 Kaggle packaging

- **Attach as Kaggle datasets:** spectra in compact parquet; candidate pools as filtered InChIKey14 + SMILES + formula + mass + fingerprints; models as checkpoints.
- **Keep provenance and licence notes** for every attachment, since prize review requires reproducibility.
- **Size:** large items (PubChem, the ICEBERG atlas, GeMS) must be filtered to what the notebook actually uses.

---

## 7. Dead ends

- **No open timsTOF natural-product standards library** exists beyond train. MoNA's timsTOF records are all Enveda-180. The only MassBank timsTOF records are about 290 mislabelled mFam spectra, already in train ([section 4](#4-what-the-training-data-already-covers)).
- **No new library releases after these:** GNPS2 libraries created after 2026-08-13 (apart from a 5-spectrum user upload); MassBank after 2026.03; MS-DIAL after VS19; MSnLib after v8; Spectraverse after 1.0.2 (its embeddings record is restricted); FragHub after March 2026; MassSpecGym after v1.5.
- **No neutral-loss database** other than METLIN-NL, which is banned.
- **No open natural-product spectral library found** for mycotoxins and fungal metabolites, marine toxins, cannabinoids, phytohormones, glucosinolates, ginsenosides and saponins, tannins, actinomycete metabolites, Korean collections, or TCM (Science Data Bank's TCM-MS2Link is derived from existing libraries).
- **Not usable:**
  - DTU fungal metabolite library: download page returns 404, contact only.
  - CDRI TMS: search-only, all rights reserved.
  - WEIZMASS: on request.
  - PMhub: aggregated from METLIN/mzCloud.
  - PeakForest/MetaboHUB: needs an API token.
  - PhytoHub: collated from MassBank/ReSpect.
  - Maillard glycation library and ArchLips: no structures or in-silico only.
- **Repository sweeps** of Dryad, Harvard Dataverse, OSF, Hugging Face and GitHub found nothing else new.
- **Regional sources found no new natural-product or timsTOF reference spectra:**
  - Chinese: Science Data Bank (about 30 English/Chinese queries), NGDC Database Commons, university Dataverses.
  - Japanese: MassBank Japan (a mirror of MassBank-data), DDBJ MetaboBank, J-STAGE Data.
  - Korean, Latin American, Indian (CDRI is search-only), African (ANPDB spectra are CFM-ID predictions), Australian.
  - European national Dataverses and Mendeley Data.
  - Unreachable or not checkable: RIKEN PRIMe, NuBBEDB, RefMetaPlant, CNKI (login).
- **Software-bundled libraries** mirror train sources:
  - MS-DIAL, MS-FINDER, SIRIUS, MZmine, OpenMS, El-MAVEN, Bioconductor packages, patRoon, MetFrag.
  - The only exceptions are the Snyder and margheRita libraries in 5.1.
- **No open interlaboratory MS/MS dataset** of the same standards across Orbitrap, QTOF and timsTOF. Oberacher/MSforID is commercial. Hopley, Bazsó and NORMAN interlab trials released no curated spectra.
- **No public small-molecule forward model trained on timsTOF.** Prosit-timsTOF and similar are peptide-only.
- **No downloadable mzCloud, METLIN MS/MS or NIST subsets.** NIST23/26 cannot be exported to MSP.
- **Not available:**
  - GNPS MASST indexes: query-only.
  - ICEBERG atlas bulk access: needs a login.
  - HMDB, FooDB, T3DB: Cloudflare blocks scripted downloads.
  - Enamine downloads: login required, and its terms of use ban ML use.
  - SuperNatural 3.0, UNPD and NuBBEDB sites: offline.
- **No public data found for:** MS2Mol/EnvedaDark, Spec2Mol, MARASON, or the "MassSpecGym in the Wild" synthetic *spectra* (its decoder pretraining *structures* are public as `harrylau/ms-gpt-18`).
- **Not relevant:** MassIVE-KB (proteomics only); MoNA "IMS" and QCEIMS (in-silico EI); CCS databases (no MS/MS).
- **No other CASMI 2026 material** outside Kaggle; CASMI 2012 pages return 404.

---

## 8. Method and caveats

- **How this was compiled:**
  - Seven category agents covered open libraries, cross-instrument/timsTOF data, benchmarks and hubs, unlabelled repositories, structure databases, simulated spectra, and commercial/eligibility.
  - Two gap sweeps followed (natural-product data; new releases and models), then three saturation and verification passes (new search strategies; regional and software-bundled sources; licence/count/Kaggle verification).
  - I checked key claims directly:
  - the Kaggle data, overview and rules text and forum rulings;
  - Zenodo records for Enveda-180, TIMS-Bench, ISDB, MassFormer, MultiMS2 and the GNPS-cleaned library;
  - GNPS library URLs and sizes;
  - the CASMI 2022 new-structure count;
  - the gnps "ToF" = timsTOF finding;
  - all train-coverage and cosine statistics, computed from the local `train.parquet`.
- **Overlap estimates** come from InChIKey first blocks on samples, without tautomer canonicalization (about 1.6% error). They are estimates where marked.
- **Downloads:** only samples were downloaded, mostly ≤5 MB via HTTP range requests. Several servers ignored range requests and briefly streamed larger files (MetaboAnalyst about 580 MB, a MassBank API call about 486 MB, GNPS2 API responses of 34–105 MB, and a few 8–77 MB library files). Each was truncated or deleted immediately and none was executed.
- **Saturation evidence:** after the main search, three independent sweeps used strategies the first agents hadn't:
  - **Strategies:** citation chasing through OpenAlex (works citing MSnLib, MassSpecGym, DreaMS, MultiMS2, Spectraverse, FIORA, CFM-ID 4, MIST and others, plus reference lists of nine 2025–26 reviews); DataCite, OpenAIRE, OmicsDI, re3data and Europe PMC full-text searches; 15 Zenodo communities; the live GNPS2 library list; Kaggle, Hugging Face and GitHub API searches; regional repositories; and libraries bundled with software.
  - **Result:** they found only small additions: ORNL MetaSci, CEMBIO oxylipins, BOKU, the sea-cucumber glycosides, Snyder/margheRita, `harrylau/ms-gpt-18` and a few raw standards sets. Later queries returned only items already listed.
  - **Conclusion:** the catalog is saturated for freely available labelled MS/MS spectra.
  - **Still open:**
    - no natural-product reference spectra on timsTOF beyond train and TIMS-Bench;
    - no `[M-H2O-H]-` in volume;
    - a long tail of raw standards runs on MassIVE that need extraction.
  - **Releases to re-check before the deadline:** GNPS deposits, MassBank, the MetaSci ring trial's other labs, and the ORNL files once OSTI stops rate-limiting.
- **Verification pass:** a dedicated pass checked the previously flagged licences and counts against GNPS, MoNA, MassIVE, MetaboLights, Zenodo and Kaggle APIs, plus 5 random High-rated entries. Its corrections are applied above.
- **Still unverifiable:**
  - the BOKU compound count (only in a supplementary table);
  - the training data of the ICEBERG atlas model (not stated anywhere);
  - the N-ACYL-DIPEPTIDES licence (no statement exists);
  - MS2 totals for four of the six MetaboLights studies;
  - RefMetaPlant (site unreachable on three attempts) and the hosting of the ChemRxiv reproducibility-flags release;
  - exact new-molecule counts for REFRAME and multiplex libraries (would need full downloads).
- **Rules can change.** Re-check the forum's external-data threads before final submission.
