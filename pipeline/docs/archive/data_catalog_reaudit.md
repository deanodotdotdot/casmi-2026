# Re-audit of the data catalogue for the isomer re-ranker (10 November 2026)

A summary of one working session: a review of the data catalogue ([other_data.md](../../other_data.md)), the data
inventory ([data/README.md](../../data/README.md)) and the pipeline as it stands ([README](../README.md),
[recall](../results/README.md), [formula → isomers](formula-to-isomers.md)), followed by a web search for sources the
catalogue lacks. The question was which data we should be using and are not, with the pending isomer re-ranking stage
in mind, and not limited to spectra.

This is a note, not policy, and nothing here is built. `other_data.md` was not updated; the new entries and dead ends
below are still to be added there.

Every claim is marked with its source:

- **(local)**: read or measured in this checkout during the session.
- **(agent)**: reported by one of four web-search agents (Claude Opus 5.5, medium effort), each of which checked the
  catalogue by name before reporting. What the agent verified is stated; "snippet only" and "not opened" mean
  unverified.
- **(legacy: path)**: read in a record of the archived pipeline, paths relative to `legacy-pipeline/`.

## In short

Neither the catalogue nor the search turned up a large untapped source. The catalogue is close to saturated for
measured, labelled MS/MS spectra: no new timsTOF natural-product library, no forward model that covers the test's
adducts, and no new large natural-product library were found. The main gap is that **the new pipeline does not yet
use data already on disk**: the reference spectra, and the literature counts its own index carries. The search added
a handful of small, cheap items, and several of its suggestions repeat experiments the legacy pipeline already ran to
a null.

## What the new pipeline uses, and what it leaves on disk

The three stages read the query's own precursor and peaks, and the index of 90,476,057 known structures (PubChem of
26 October 2026, COCONUT of October 2026, the libraries' molecules). They read nothing else (local).

| held, not used | what it would give | evidence |
|---|---|---|
| The cleaned reference table (`build/clean/combined.parquet`: train and 22 other sources) | Library search: a test molecule with a public spectrum is found by its spectrum. No stage of `pipeline/` reads reference spectra. | The legacy board readings put 0.16-0.19 of the test in reach of library search (legacy: `results/kaggle/README.md`, as cited in [formula-to-isomers.md](formula-to-isomers.md)). |
| The index's own `pmid_count`, `patent_count`, `n_taxa` and source flags | A spectrum-blind order of the candidates. `submission.py` hands on each molecule's first 25 candidates unranked. | An independent audit of MassSpecGym ("MassSpecGym in the Wild", arXiv 2606.19624 v2) reports PubChem's default order, with no spectrum, at 49.98 % hit@1 when the formula is known (agent, read the arXiv HTML). |
| Simulated spectra for the biological candidates | Spectrum evidence for candidates with no measured spectrum, as a lookup instead of a simulation at run time. | The index holds 1,125,890 biologically annotated structures under 181,687 formulas (local, counted from `build/formula_to_isomer/index/`). `data/isdb/` covers about 150,000 of them (legacy: `results/rankers/isdb/README.md`). Catalogued and not downloaded: ISDB's Wikidata files (about 1 M structures) and the ICEBERG PubChem atlas, which serves one file per formula and so fits a formula-first design. |
| DreaMS weights, TIMS-Bench's ten unlabelled timsTOF studies | The spectrum encoder's initialisation and timsTOF adaptation, when a ranker is trained. | In `data/dreams/`, `data/tims_bench/`. |

A caution on the third row: the legacy stacks found that simulator scores separate same-formula isomers (within-formula
AUC 0.78-0.92) and adopted none of them: ISDB +0.0021 [-0.0024, +0.0070], ICEBERG -0.0009 [-0.0072, +0.0052] expected
board delta (legacy: `results/rankers/isdb/README.md`, `results/rankers/iceberg/README.md`). Precomputing removes the
run-time cost that limited them, not that result.

## New from the search

### Per-structure priors (no spectrum)

| source | what it is | verified | reading |
|---|---|---|---|
| PubChem Literature dump: `ftp.ncbi.nlm.nih.gov/pubchem/Literature/` `cid_literature.tsv.gz` (276 MB), `literature_linked_to_cid.tsv.gz` (1.5 GB) | CID to literature records dated 2026-10-22, including publisher deposits (Springer, Thieme, Wiley), with citation strings | agent: listing and README opened, both files sampled | **Worth building.** Fresher and wider than `CID-PMID.gz`, which the agent reports was last updated 2025-08-29 (and `taxonomy2cid` 2025-08-26; the legacy `results/gap/sid/README.md` gives the same date for `CID-PMID`). Also allows a per-journal count (J Nat Prod, Phytochemistry, Planta Med, ...) that marks isolated natural products with few PubMed records. Untested here. |
| PubChem `Substance/Extras/SID-Map.gz` (3.4 GB) with the source table `pubchem.ncbi.nlm.nih.gov/rest/pug/sourcetable/substance/CSV` | Per CID, which depositors list it; 547 of 937 sources are tagged "Chemical Vendors". Natural-product standard vendors present: MedChemExpress 116,896 substances, TargetMol 98,225, Selleck 15,797, BioCrick 14,558, ChemFaces 9,730, Biopurify 1,127. Not depositors: AnalytiCon, PhytoLab, Extrasynthese. | agent: listing, README and source table opened, head sampled | One cheap test; expect little. See "The vendor reading" below. |
| PubChem `Compound/Extras/CID-Identifiers.tsv.gz` (94 MB) | CAS RN, NSC, Wikidata, UNII, FEMA and other identifiers per CID | agent: sampled | Medium-low: a "has a CAS number" flag, partly redundant with the flags held. |
| PubChem chemical-organism co-occurrence (`pubchem/Cooccurrence/literature/cooccurrence/chemical_organism/`) | Text-mined organism co-mentions for 725,397 CIDs | agent: opened | Medium-low; correlates with literature volume. |
| UniChem per-source mappings (`ftp.ebi.ac.uk/pub/databases/chembl/UniChem/data/wholeSourceMapping/src_id22/`, CC BY 4.0) | CSD crystal structures (222,514 CIDs), BRENDA (109 k), MolPort in-stock, others | agent: three files downloaded | Low-medium: "has a crystal structure" and BRENDA are not among the flags held. |
| PubChem `CID-Date.gz` (315 MB) | The date a CID first appeared | agent: sampled | Low; unmeasured. |
| Selleck L1400 natural-product library SDF (about 3,700 compounds); AnalytiCon MEGx/NATx/MACROx release of 2026-09-01 (`ac-discovery.com/wp-content/uploads/{MEGx,NATx,MACROx}_Release_2026_09_01.7z`) | Vendor screening libraries, no login | agent: Selleck head downloaded; AnalytiCon archive not opened | Small over `SID-Map`, except AnalytiCon, which does not deposit to PubChem and supplied CASMI 2022's natural products. |
| MetabFlow (NAR 2026; `bddg.hznu.edu.cn/metabflow`, no licence stated) | 7,711 ingested natural products and their metabolites; 37 % of 1,168 sampled rows have no PubChem CID | agent: sampled | Small, but structures genuinely outside PubChem (sulfates, glucuronides): candidates for the third class, not for the re-ranker. |

Where Enveda's standards come from was not found. The TIMS-Bench preprint says its plant natural products were
"procured commercially" and names no vendor; Enveda's GitHub organisation and MassIVE deposits hold no natural-product
standards list (agent).

#### The vendor reading

The agent tested the vendor counts on the Enveda NP examples: for each answer, two random biological same-formula
isomers and two random others from the index, with their PubChem depositors fetched over PUG REST. Its sample included
68 molecules of the held-out slice (see "Provenance"); the figures below are recomputed on the 162 dev-only molecules
(session).

| group | n | with at least one natural-product standard vendor |
|---|---:|---:|
| answers | 162 | 94 % |
| biological same-formula isomers | 310 | 11 % |
| other same-formula isomers | 324 | 1 % |

The answer has more such vendors than its biological isomer in 284 pairs, ties in 18 and loses in 8. But PubMed plus
patent counts already order 304 of the 310 pairs correctly; on the other 6 the vendor count fixes 4 and gets 2 wrong.
On these well-known molecules it adds almost nothing over what the index carries. Any gain would be on obscure natural
products with few papers, which this sample does not contain and nothing here measures.

### Models and simulated spectra

| item | what is new | verified | reading |
|---|---|---|---|
| FIORA OS v1.0.0 (`github.com/BAMeScience/fiora`, MIT; `fiora/resources/models/fiora_OS_v1.0.0.pt`, 53.8 MB) | Default weights trained on MSnLib v7 only, covering [M+H]+, [M-H]-, [M]+ and [M]-, collision energy as a covariate | agent: params JSON and commits read | **Worth a test** on negative-mode spectra: the only eligible fast forward model with [M-H]-, where GLACIER read 0.70 (legacy: `results/rankers/glacier2/`). |
| MIST (`github.com/coleygroup/MIST`, MIT, created 2026-10-10) | The training code for the Zenodo 23303289 checkpoints is now public | agent: README read | Settles eligibility only. The legacy pipeline already ran `msg_aug` with the correct padding mask and did not adopt it (legacy: `results/rankers/mist/README.md`). The audit puts it at 40.31 % hit@1 on MassSpecGym with the formula known, 9.57 % without augmentation. |
| ms-pred (commits to 2026-11-03) | Checkpoints now declare their adducts and refuse others: GLACIER and ICEBERG `msg_simulation` [M+H]+; ICEBERG `msg_all` [M+H]+ and [M+Na]+. The GLACIER weights link changed. | agent: commit diffs read | Treat a simulator's score on any other adduct as missing, not as zero. Re-check checksums of any copy held. |
| MSAlign (arXiv 2605.19752; `github.com/KrzakalaPaul/MSAlign-NeurIPS2026`, MIT; weights Zenodo 23372807, CC BY 4.0) | A retrieval model trained against same-mass PubChem negatives on DreaMS embeddings; reported R@1 47.5 on MassSpecGym's formula split, unaudited | agent: paper, README and record read | [M+H]+ only. Its best variants need MolDeBERTa, which is gated and CC BY-NC-ND (no redistribution), so it cannot ship in a Kaggle dataset; whether the Morgan variant runs without it was not confirmed. |
| NPComposer-v2 (HF `ralyn/NPComposer`, Apache-2.0) | A chemical language model fine-tuned on COCONUT; its likelihood could serve as a natural-product prior | agent: card read | Low priority, behind the literature prior. |
| Kaggle: `dmitriigluzdov/casmi26-pubchem-popularity-prior`, `sanpier/casmi-spectrum-model-v1`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `samartalwar/casmi-2026-spectral-library-massbankharmonized`, `qwertykeypadapple/casmi26-lotus-candidates` | Competitor uploads absent from catalogue section 5.10 | agent: Kaggle metadata and cards | Cross-checks only; rebuild from the original sources, as the catalogue already advises. Several bundles hold pickles. |

**Ineligible or withdrawn** (agent): msbuddy (no training code, a pickled model fetched at run time); DeepMS2Reasoner /
MS2KOSMOS (predicted spectra for 100 M+ PubChem compounds, simulator trained on NIST20); SpecBridge (withdrawn).

### Physical and chemical data

Nothing in this group is likely to move the score on its own (agent's own judgement, and mine).

| item | what it is | verified | reading |
|---|---|---|---|
| PubChem experimental CCS table (Zenodo 15129712, CC BY 4.0, 4.8 MB) | 26,204 records for 9,521 CIDs with their adducts; 4,300 CIDs with two or more adduct types | agent: downloaded and parsed | A new use of catalogued CCS data: adduct labels for a model of which adducts a structure forms. Low; see the next section. |
| Kruve lab `adduct_formation` (GitHub, no licence stated) | About 2,500 compound × lab rows with [M+H]+ and [M+Na]+ labels | agent: sampled | Overlaps the row above. |
| Kruve lab ionisation-efficiency sets (`Ionization_Efficiency_Collection`, `MS2Quant`; no licence stated) | logIE for positive and negative ESI | agent: sampled | Speculative: predicted logIE against the query's absolute base-peak intensity. Check the correlation on train before building anything. |
| IUPAC dissociation constants (GitHub, CC BY-NC 4.0); Uni-pKa (Apache-2.0), MolGpKa (MIT), pkasolver (MIT) | 24,211 pKa values for 10,626 molecules; open predictors | agent: repository pages; the predictors' training data not verified | Inputs to an adduct model at most. |
| BDE-db2 (`github.com/patonlab/BDE-db2`), ALFABET | 531,244 homolytic bond dissociation energies | agent: sampled | Low. Homolytic, neutral-molecule energies; the legacy bond-energy scorer hurt (below). |

No public energy-resolved breakdown-curve or survival-yield dataset exists beyond train and MSnLib. No evidence was
found that CCS, retention time, EI spectra or a pretrained molecule encoder (CheMeleon, MoLFormer, Uni-Mol) improves
MS/MS retrieval; the catalogue's "Low" for section 5.13 stands (agent).

### Measured MS/MS spectra

| item | what it is | verified | reading |
|---|---|---|---|
| ORNL MetaSci library | Now downloadable from ORNL's LabKey host: `labkey.ornl.gov/labkey/_webdav/BRAVE/cahill/public_data/MetaSci_Tandem_Mass_Spectrometry_Library/@files/Metasci%20metabolite_QE_QTOF_pos_neg.msp` (6.77 MB). `data/ornl_metasci/` records the OSTI download as failed. | agent: listing opened, first 2 MB sampled (1,405 spectra, all QE-HF; energies 10-60; [M+H]+, [M-H]-, [M+Na]+, formate, [M+NH4]+) | **Take it.** A clean instrument × adduct × energy grid; 5 of 89 sampled molecules new. Licence still unstated. |
| MassBank 2026.11 (released 2026-11-09) | Mostly environmental compounds and psychoactive substances; MSSJ adds 326 "natural product" spectra of 25 molecules, 1 new | agent: release notes and the MSSJ records | Take for completeness; supersedes the catalogue's dev-branch row. |
| GNPS-ALKYLAMINES-LIBRARY (13,854 spectra) and GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY (2,148), `library.gnps2.org/api/libraries/<name>/mgf` | Standard libraries train's GNPS snapshot covers only partly: 177 of 1,608 and 137 of 904 sampled molecules are not in train | agent: first 6 MB of each | Small; bile-acid and amine conjugates, low weight. |
| MetaboLights MTBLS14343 | An Agilent 6546 QTOF arm of the MetaSci ring trial whose timsTOF arm is MSV000101494; MS/MS at 10, 20 and 40 eV; about 258 annotated features per table with SMILES | agent: study JSON, listing and one table | QTOF ↔ timsTOF pairs for the same standard mixes, after MS2 extraction from raw files. The other three labs were not found. |
| NIH natural-product library raw runs on Bruker maXis II HD (MSV000080492, MSV000080500, MSV000080554, MSV000080555, MSV000078708) | The raw sources of the GNPS NIH-NP libraries in train, about 4,500 natural products, 4-52 GB each | agent: MassIVE metadata only | Re-extraction could yield rare adducts on a Bruker QTOF. Labour-intensive, unverified. |
| Small sets: USER-CONTRIBUTED-GNPS2 (37 spectra, 7 new molecules, phosphonates); triterpenoids on maXis II (Plants 2024, 13, 3278; 44 standards, peak lists unverified); capsaicinoids (Zenodo 15088148; 27 spectra, names only); steroidal glycosides (Zenodo 17550872, raw) | | agent: mixed | Tiny. |

Nothing new from MS-DIAL (VS19 still the latest kit), MSnLib, Spectraverse, FragHub, MultiMS2 or MassSpecGym. The
GNPS2 external page says its preprocessing is discontinued (last full export 2026-03-29); only `GNPS-LIBRARY.mgf` is
still refreshed, and it grew by 7.5 KB since the download of 23 October (agent).

## Already answered by the legacy pipeline

Several of the search's suggestions repeat experiments on record. They are listed so that nobody rebuilds them.

| suggestion | legacy result | record |
|---|---|---|
| PubChem substance-record counts (the core of a vendor count) | A null: no headline group moved by more than a random column does | legacy: `results/gap/sid/README.md` |
| COCONUT's `collections`, organisms, DOIs, annotation level, CAS | A null: expected board delta -0.006 to -0.009 | legacy: `results/gap/coconut/README.md` |
| The pool's source flags as tree features | Harmful (-0.055 at a tier-B share of 0.2): the trees learn the flags from how the benchmark tier was built | legacy: `results/rankers/poolprior/README.md` |
| A structure prior (natural-product likeness and related) | A small gain: +0.0089 on dev, +0.031 on CASMI 2022's 392 new molecules; registered, not a submission candidate | same |
| Whether a candidate can form the observed adducts, by rule | Within-formula AUC 0.55; "not worth a follow-up", because the contrastive ranker is already right where the rule is | legacy: `results/rankers/adductfit/README.md` |
| Bond dissociation energies as fragment weights | The physical table hurt (-0.0215); a fitted fallback failed its gate | legacy: `results/rankers/fragbde/README.md` |
| MIST `msg_aug` fingerprints | Run with the correct mask; not adopted | legacy: `results/rankers/mist/README.md` |

A learned adduct model on train's own per-molecule adduct sets is the one physical signal the search agent would
build, and it differs from the legacy rule. I would expect the same outcome, for the reason the legacy page gives.

## Two cautions for the re-ranker

- **Measure a spectrum-blind baseline first.** "Separability Is Not Alignability" (arXiv 2610.37979; code
  `github.com/autonlab/msms-retrieval`, MIT) finds that rankers trained against candidate negatives learn a
  spectrum-independent prior over the decoys, worth 0.12-0.14 MRR (agent, read the arXiv HTML). The legacy contrastive
  ranker's within-formula AUC of 0.92 should be read against prior features alone on the same negatives.
- **Offline wins have not transferred on the board.** Public notebooks report a learned isomer re-ranker costing 0.058
  and a longer-trained neural scorer (offline MRR 0.484 → 0.718) costing 0.019; letting a neural model move rank 1
  scored 0.448 and 0.359 against 0.472. The top public notebook was at 0.487 on 10 November; 103 of the 112 public
  notebooks at 0.460 or above share one pipeline (agent, from Kaggle kernel metadata and two notebooks read as text).
  The legacy pipeline's best was 0.420.

## Dead ends found (to add to catalogue section 7)

- ETPlib (Zenodo 22960106): embargoed until 2027-11-10.
- Already in train through GNPS: NEO-MSMS oxylipins (Zenodo 8345059), WineDB (MSV000102315), and every other GNPS2
  standard library sampled (0-1 new molecules each).
- Repacks or in-silico: LipidLoop (Zenodo 22814124), MassCube DB (Zenodo 19121645, a pickle), the pan-repository
  bile-acid archive (Zenodo 21941572, the MassQL libraries already listed).
- MoNA exports not named in the catalogue (Polyphenol_neg, QiaoLab_PGN, EMBL-MCF_2.0, acylcarnitines): essentially
  nothing new.
- Banned or risky by source: METLIN-based in-source-fragment work; adduct-frequency tables built with NIST17;
  proton-affinity predictors trained on the NIST-hosted compilation.
- No downloadable rule tables: MESSAR, molDiscovery, ChemFrag, CFM-ID and MS-FINDER rules beyond the tools themselves.
- Blocked: ZINC (CAPTCHA), MedChemExpress (Cloudflare), CAS Common Chemistry (API by request, CC BY-NC), MiMeDB, BMDB,
  SMPDB.
- Not found: any host ruling after 21 October 2026. The agent could not read the Kaggle forum, so this is
  unconfirmed, not confirmed absent.

## What I would do first

1. **Port library search and a literature-prior order into the new pipeline.** The two largest gaps, both on data
   already held.
2. **Rebuild the counts from the PubChem Literature dump**, with the natural-product-journal count beside them.
3. **Test FIORA on negative-mode spectra, and ISDB's Wikidata files for coverage** of the 1.13 M biological
   structures.
4. **Fetch the ORNL file and MassBank 2026.11**; add the two alkylamine libraries if conjugates are wanted.
5. **One cheap test of the vendor count** on molecules with few papers, if a set of them can be assembled; otherwise
   leave it.

## Provenance and caveats

- **The held-out slice was read once, by mistake.** My brief to the priors agent did not name
  `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`. Its vendor test sampled all 250 Enveda NP examples; 231 had an
  answer in the index, and 68 of those are in the held-out slice. It read their PubChem depositor names and the
  index's counts; no model or parameter was fit and nothing was chosen from the reading. The agent's own figures
  (231 answers, 410 / 25 / 10 pairs) include those molecules and are not used here; the figures in "The vendor
  reading" are recomputed on the 162 dev-only molecules.
- **(session) figures cannot be reproduced from this checkout.** The vendor test's scripts and fetched files, and the
  agents' sampled files, were written to the session's scratch directory and are not in the repository.
- **Nothing was downloaded in full.** The agents sampled a few MB per file at most; counts marked as sampled are of
  the sample.
- **Unverified**, as marked above: the dates of PubChem's `CID-PMID` and `taxonomy2cid` files (the agent's reading of
  the FTP listing); the SCIEX 5600 part of the ORNL file; the peak lists of the triterpenoid set; the NIH maXis runs
  (metadata only); MSAlign's and GLACIER's own reported accuracies; the licences of the ORNL library, MetabFlow and
  the Kruve lab repositories (none stated).
- **Rules can change.** Re-check the forum's external-data threads before relying on any item here for a submission.
