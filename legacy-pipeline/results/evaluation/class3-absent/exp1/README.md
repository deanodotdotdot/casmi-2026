# c3-absent, experiment 1: census, curation and freeze of a naturally-absent class-3 cohort

Assignment `c3-absent` (owner absent-agent; branch `lab/c3-absent`, base `3f3b285`). Code: `benchmark/class3_absent/`;
tests: `tests/test_class3_absent.py`; private outputs: `build/class3_absent/` (not committed).

## The cohort rule (pre-registered; committed before the freeze and before any method reading)

Written after the census (`census.json`) and the candidate funnel, which read no method; committed before the live
PubChem spot-check's removals, the freeze, the split, the novelty diagnostics, the oracle and any channel reading.

**Universe (C0).** Library metric keys (`build/clean/combined.parquet`) whose pool rows by that key
(`build/pool/pool.parquet`) are all library-only: `cid == -1` and `in_coconut` False. Tier-1 final-slice molecules are
dropped before any property is computed (none were in the universe).

**Criteria, in order** (`benchmark/class3_absent/cohort.py`, `RULE`):

| step | criterion |
|---|---|
| C1 | absent by InChIKey block: no PubChem or COCONUT pool row keyed by any InChIKey first block of the molecule's library rows |
| C2 | the representative SMILES parses, net formal charge 0, no structure-level label flag (`charged_structure`, `salt_desalted`) on any row |
| C3 | exact mass in [157, 1159] Da |
| C4 | at least one spectrum with a test adduct (the ten of `clean.adducts.TEST_ADDUCTS`) and no label flag |
| C5 | RDKit NP-likeness > 0 (`predict.scorers.poolprior.structure_features`) |
| C6 | not a multiplex product: neither the metric key nor any InChIKey block is among the metric keys or blocks of the GNPS multiplex FILTERED partitions (`data/gnps_multiplex`, parsed with `clean.readers`) |
| C6b | **not multiplex-like**: the nearest multiplex structure (stereo-free Morgan r2 2,048 bits, own key excluded) has Tanimoto < 0.7 |
| C7 | no spectrum from enveda-180 (Enamine screening compounds) |
| C8 | not a tier-2 molecule |
| C9 | not found in PubChem by the live spot-check (below) |
| queries | at least one chosen query spectrum |

**Why C6b (a deviation from the brief's suggested rule, decided from the census only).** The FILTERED partitions match
only 1,205 universe molecules by key, while the gnps ingest holds 8,664 absent molecules, and the gnps timsTOF remainder
is plainly the same synthesis program (bile-acid esters with arbitrary alcohols, tetrazole and bromo esters): 80 % of the
320 gnps timsTOF NP-like molecules not matched by key have a FILTERED multiplex structure at Tanimoto >= 0.7 (a scratch
tabulation of `build/class3_absent/nn_multiplex.parquet`, written by `multiplex.py --nearest`; the frozen cohort records
each molecule's `nn_multiplex`, and the README's census section below gives the counts). GNPS hosts many more synthesis and MassQL-propagated libraries than the FILTERED partitions
(`data/gnps_multiplex/gnps2_libraries.json`: the multiplex ALL partitions, the C24/C27/C28 bile-acid and alkamine
modification libraries, the conjugated-metabolome and carnitine MassQL libraries, N-acyl dipeptides, acyl amides and
esters), and the competition train's gnps rows carry no sub-library (`source_id` is `train:<row>`). 0.7 is the
judge's "close" side of its analogue diagnostic; it is a choice, not a fitted threshold.

**C9, the live PubChem spot-check** (`benchmark/class3_absent/pubchem.py`): a seeded sample of 150 of the C1-C8
candidates (seed 20261106), each looked up through PUG REST by every full InChIKey of its library rows and every first
block (metric key and row blocks), one request every 0.35 s. Molecules found are removed from the cohort. **Fallback,
run only if its condition occurs:** if 3 or more of the 150 (2 %) are present, every candidate is looked up the same way
and every hit removed. If the service is unreachable, that is recorded and C9 removes nothing.

**Strata (fixed now).**
- Instrument: `timsTOF` (at least one chosen query spectrum on timsTOF) or `other`. **Headline stratum**: timsTOF if at
  least 100 dev molecules are in it, otherwise all instruments with timsTOF as a sub-stratum.
- Source: `gnps ingest only` (every spectrum from the competition train's gnps ingest, whose GNPS sub-library cannot be
  audited) or `other sources`. A "naturally absent" claim is made only for `other sources`; the gnps stratum is labelled
  "provenance unauditable" in every reading.
- Chemistry: the primary class of `common.chemistry` (bile acid or steroid; peptide; N-acyl amino acid or amide
  conjugate; glycoside; alkaloid N-heterocycle; lipid or fatty acyl; other), first match in that order.

**Split.** 70/30 dev/confirmation, blocked by generic Murcko scaffold (an acyclic molecule is its own block): the blocks
in the order of sha256("c3-absent-split-v1", block), dealt to dev until it holds 70 % of the molecules
(`common.scaffold_split`). Only the dev part is read in this session; the confirmation part is never read.

**Query spectra.** Per molecule at most 16 of its unflagged test-adduct spectra: timsTOF first, then the others; within
each, round robin over the adducts in `TEST_ADDUCTS` order, rows within an adduct by observation key
(`common.choose_queries`).

**Freeze.** `cohort.json` (every molecule with its structural-absence evidence, source history, exposure, split, strata
and query observation keys), its sha256 in `cohort.sha256`, and `cohort_manifest.json` (funnel and composition).

**Characterisation (step 6, after the freeze).** The shared novelty diagnostics (`nn_lib`, `nn_poolA`, `scaffold_seen`;
`benchmark/class3_absent/novelty.py`) on the dev part with the whole cohort hidden, and on tier 1's dev groups (would-be A,
B, 3) under the standard class-3 condition; the oracle reach with perfect retrieval (`rankers/class3/oracle.py`'s
definition) on the dev part.

## Deviations after the rule was committed (none touches a reading)

- **C9's fallback ran; the sample's hits are withdrawn PubChem records; the registered sweep was refused midway and
  completed by batched live lookups.**
  - The seeded sample found 4 of 150 candidates by a single full-InChIKey lookup (`pubchem_spotcheck.json`), so the
    registered fallback condition (3 or more) occurred. Each of the 4 CIDs has no substance (SID), no synonym and no
    parent (PUG REST, checked by hand on 6 November 2026), and PUG REST's first-block and batched lookups, which return
    live compounds only, do not return them: they are withdrawn (non-live) records, which is why the pool, built from
    PubChem's live CID files (`pool/pubchem.py`), lacks them. The 4 are removed, as the registered text says.
  - The fallback sweep ran "the same way" (single full-key and block requests, 0.3 s apart) from 00:24. At about 00:47,
    after 1,925 molecules (its log counts 23 found), PubChem began refusing every request from this machine (HTTP 503
    `PUGREST.ServerBusy`, header "too many requests per second or blacklisted", our own request counters green; the IP
    is shared with two sibling agents). The sweep held its results in memory and was stopped at 1,975 molecules; its
    per-molecule results are lost.
  - **Replacement**: every candidate's full InChIKeys and first blocks are looked up again by PUG REST's batched lookup
    (100 keys per POST, one request a second or slower, ServerBusy waited out by its Retry-After for up to an hour,
    resumable), then a SID check of every CID found (`pubchem.check_batched`, `pubchem_live_all.json`). It sees live
    compounds only, so **C9 removes the molecules present in PubChem's live compounds** (plus the sample's 4 withdrawn
    ones). This is the scientifically meaningful test of "absent from PubChem today"; withdrawn records outside the sample
    are not searched for. Decided before the freeze and before any method reading.
- **The frozen file is columnar** (`columns` and one row per molecule), so that it is about the size of
  `benchmark/frozen/tier2.json`; `benchmark.class3_absent.cohort.read_cohort` reads it.

## The census (`census.json`)

The pool snapshot: `/home/dean/mass-spec/build/pool/pool.parquet`, 2,567,708,238 bytes, modified 2026-11-05 16:34:51
UTC, 93,003,451 rows, maximum CID 179,257,103, sha256 `2a1a9ebbace0dd98c6767689f107399bd3448bb50493c9a65f443a64f8dcda09`.
The library: `build/clean/combined.parquet`, 2,235,970 rows, 274,785 metric keys, sha256
`02184f6de4dad6b12b7cc643a0ed7a152ade378b8946a112ea602c9c4deeb252`.

- **Universe: 15,816 molecules**, the manager's count. Each has exactly one pool row, its library-only row; 1 library key
  has no pool row at all; no universe molecule is in the final slice. **2 are false absences by key mismatch** (an
  InChIKey block of their rows keys a PubChem row). The library-only row carries another database's flag for 313
  (PubChemLite), 183 (NORMAN) and 128 (ChEBI) molecules.
- **Sources** (molecules with any spectrum from): gnps 8,664, enveda-180 4,870, pluskal_ms2 1,039, spectraverse 921,
  msdial 301, massbank 145, riken 76, mona 44, gnps_library 40, then a tail. Every train-ingested row's `source_id` is
  `train:<row>`, so no GNPS sub-library is recorded for the gnps ingest; the sub-libraries recorded (8 named ones: REFRAME,
  Tuebingen, MoNA natural products, Snyder; and 64 GNPS `CCMSLIB` spectrum ids) are those of the non-train sources.
- **Multiplex products by key: 1,205** (all by metric key; primary source gnps 1,186, spectraverse 18, massbank 1).
  **enveda-180: 4,870** (4,713 with no other source), none a multiplex product.
- **Instruments**: Orbitrap 7,591, timsTOF 6,663, QTOF 1,740 molecules (non-exclusive). **Test adducts**: 15,410 molecules
  have one, 15,380 unflagged, 6,597 unflagged on timsTOF.
- **Mass**: 15,073 in [157, 1159] Da, 393 below, 350 above (median 340.2). **Charge**: 15,798 neutral, 18 cations.
- **NP-likeness > 0: 7,863** (median -0.009). **Chemistry** (primary class): N-acyl amino acid or amide conjugate 4,581,
  alkaloid N-heterocycle 3,915, other 3,041, lipid or fatty acyl 1,696, bile acid or steroid 1,667, peptide 658,
  glycoside 258.
- **Exposure**: 1,010 in tier 1 (all of them the would-be-3 proxy, all in `exclude_keys.txt`), none in tier 2; by the
  ranker's split (`ranker.data.molecule_split`, `n_val` 3,000, E2's preset; not re-read from the checkpoint) 14,652 in its
  training split, 154 in validation, 1,010 excluded; 15,768 have competition-train rows. MassSpecGym membership was not
  determined (no molecule list among the inputs).

**The funnel** (`cohort_manifest.json`, `funnel`): 15,816; C1 15,814; C2 15,796; C3 15,061; C4 14,912; **C5 (NP-like)
7,326**; C6 (not multiplex by key) 6,589; **C6b (not multiplex-like) 5,162**; C7 (not enveda-180) 5,079; C8 5,079.

**What the census says about the hypothesis.** The FILTERED multiplex partitions explain far less of the gnps ingest's
absent molecules than expected (1,205 of 8,664). The rest is not natural chemistry for the most part: among the gnps
molecules that pass C1 to C6, the timsTOF ones are the multiplex program's own conjugates (bile-acid esters and amides with
arbitrary alcohols and amines), and the Orbitrap and QTOF ones are dominated by reductive-amination N-alkyl amino acids,
N-acyl amides and esters: the chemistry of GNPS's other synthesis and MassQL-propagated libraries
(`data/gnps_multiplex/gnps2_libraries.json` lists them). C6b removes most of the first kind; the second kind is mostly not
close to a FILTERED structure and stays, in the `gnps ingest only` stratum, labelled "provenance unauditable". The
`other sources` stratum (spectraverse, BOKU flavonoids, MSnLib, RIKEN, MoNA, MS-DIAL, ...) is the only part with a
naturally-absent claim, and none of it has a timsTOF spectrum.

## Structural-absence evidence

- **The pool snapshot** (above) by metric key (C0) and by every InChIKey first block of the molecule's library rows (C1:
  2 false absences by key mismatch removed).
- **Live PubChem, the brief's spot-check** (`pubchem_spotcheck.json`): 150 seeded candidates, every full InChIKey and
  first block by single PUG REST requests 0.35 s apart. 4 found (2.7 %, Clopper-Pearson [0.7 %, 6.7 %]), all by full key,
  all CIDs below the snapshot's maximum; all 4 are withdrawn records (no SID; checked by hand, see the deviations), so **0
  of 150 are in PubChem's live compounds**. That record predates the SID check, so it has no `live` fields.
- **The stopped single-lookup sweep** (the registered fallback, as run): its log (`build/class3_absent/pubchem_all.log`,
  not committed) counts 23 found among the first 1,925 molecules (1.2 %) before PubChem refused the machine; the
  identities were lost with the process. Single lookups also return withdrawn records, and the complete live check below
  finds only 3 live hits among all 5,079, so most of those 23 were withdrawn records.
- **Live PubChem, every candidate** (`pubchem_live_all.json`, 6 November 2026 01:35 to 01:37 CET): 5,086 full InChIKeys and
  5,282 first blocks in 104 batched requests. **3 of 5,079 candidates are in PubChem's live compounds (0.06 %,
  Clopper-Pearson [0.01 %, 0.17 %])**: `RSRFURJMCNJVOW` (CID 7373, by full key), `SDKGPQATIBZWES` (CID 136023694, by block)
  and `UXNWJLSRLNSHSI` (3 CIDs, by block). None has a CID above the snapshot's maximum, so the misses are the pool's
  filters (`pool/pubchem.py`: mass range, elements, parent compound, single fragment), not later additions. Removed
  (C9), with the sample's 4 withdrawn-record molecules: 7 in all.
- Not searched: PubChem tautomers keyed by another first block (InChI's mobile-H layer makes them rare), and withdrawn
  records outside the sample. COCONUT absence is the pool snapshot's only (no live COCONUT query).

## The frozen cohort (`cohort.json`, `cohort.sha256`, `cohort_manifest.json`)

**5,072 molecules, sha256 `5947e9489808f99d0a4e743127da045f0531bfaecbd87926131fd1f9638e8cfb`**, committed in `ade69ad`
before any characterisation or reading. 1,999 blocks; **dev 3,551, confirmation 1,521**.

- Dev part: **49 timsTOF molecules** (51 timsTOF query spectra), so the **headline stratum is all instruments** (the rule's
  100); 2,999 `gnps ingest only`, **552 `other sources`**; 6,954 query spectra.
- All 5,072: primary source gnps 4,331, spectraverse 698, BOKU flavonoids 18, MSnLib (pluskal_ms2) 11, then single
  digits; chemistry other 1,703, lipid or fatty acyl 1,380, N-acyl amino acid or amide conjugate 589, bile acid or steroid
  541, alkaloid N-heterocycle 414, peptide 244, glycoside 201.
- **Exposure**: 4,945 in the contrastive ranker's training split, 64 in its validation split, 63 excluded (the 63 tier-1
  molecules: they are the timsTOF stratum, the would-be-3 proxy's molecules that are neither multiplex products nor
  multiplex-like); 5,049 have competition-train rows. **About 97.5 % of the cohort was probably a training positive.**

## Characterisation (`novelty.json`, `characterisation.json`)

The shared diagnostics (stereo-free Morgan r2 2,048 bits), the cohort's dev part with the whole cohort hidden, and tier 1's
dev groups under the standard class-3 condition:

| panel | n | `nn_lib` median | `nn_lib` [0, 0.3) / [0.3, 0.5) / [0.5, 0.7) / [0.7, 0.85) / [0.85, 1] | `nn_poolA` median | scaffold seen (of cyclic) | acyclic |
|---|---|---|---|---|---|---|
| cohort dev | 3,551 | **0.727** | 0.3 / 4.4 / 37.3 / 36.4 / 21.6 % | 0.733 | 90.1 % | 1,719 |
| tier-1 dev, would-be A | 894 | 0.645 | 1.0 / 20.8 / 38.4 / 29.6 / 10.2 % | 0.784 | 81.0 % | 41 |
| tier-1 dev, would-be B | 242 | 0.633 | 0.8 / 25.6 / 41.3 / 25.2 / 7.0 % | 0.688 | 77.8 % | 8 |
| tier-1 dev, would-be 3 (proxy) | 1,010 | 0.619 | 0.0 / 10.9 / 68.0 / 18.6 / 2.5 % | 0.669 | 74.7 % | 58 |

**The oracle reach with perfect retrieval** (`rankers/class3/oracle.py`'s definition) on the dev part: **1,443 of 3,551
(40.6 %)**, against would-be A's 40.5 % and the proxy's 4.4 % (`results/rankers/class3/README.md`, `oracle_t1.json`). By
stratum (`characterisation.json`): gnps ingest only 42.0 %, other sources 33.2 %; **timsTOF 2 of 49 (4.1 %)**, other
41.2 %; N-acyl amino acid or amide conjugate 63.9 %, alkaloid N-heterocycle 52.7 %, lipid or fatty acyl 46.4 %, glycoside
41.3 %, other 30.9 %, bile acid or steroid 22.7 %, peptide 21.9 %.

**What it says.**
- The cohort is absent from PubChem and COCONUT but **not structurally novel**: its nearest visible library structure is
  closer than any tier-1 group's (median 0.73; 22 % at 0.85 or more), 90 % of its ring scaffolds are seen, and half of it
  is acyclic (lipids, N-alkyl amino acids, acyl amides). Its absence is the absence of a homologue or a conjugate from the
  databases, not of a new chemotype: library-dense series (lipid species, amide and amine conjugate libraries).
- Its oracle reach is would-be A's, not the proxy's. Its timsTOF stratum (the proxy's non-multiplex-like remainder) reaches
  4.1 %, like the proxy.
- Bit fingerprints saturate on long acyl chains (chain-length homologues of a lipid share their Morgan bits), so
  `nn_lib` overstates the closeness of the lipid class (`other sources | N-acyl amino acid or amide conjugate` has a
  median of 1.0, `characterisation.json`).

## Limits

- **Provenance.** The gnps ingest's sub-library cannot be audited from the library (`train:<row>`); its stratum (2,999 of
  3,551 dev molecules) is dominated by reverse-metabolomics and MassQL chemistry that C6b does not catch. Only the
  `other sources` stratum (552 dev) supports a naturally-absent claim, and it is mostly spectraverse lipids.
- **Instrument.** No `other sources` molecule has a timsTOF spectrum; the 49 timsTOF dev molecules are all tier-1 proxy
  molecules from the gnps ingest.
- **Exposure.** About 97.5 % of the cohort is in the ranker's training split (by the code's split rule, not re-read from
  the checkpoint); MassSpecGym membership is not determined.
- **Choices.** C6b's 0.7 and NP-likeness > 0 are choices; NP-likeness admits synthetic bile-acid conjugates (scores
  near 2).
