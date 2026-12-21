# From twenty formulas to isomers (design, 10 November 2026)

The third stage of the new pipeline: the formula scorer hands on a molecule's 20 best formulas, and this stage turns
them into candidate 2D structures for the ranker.

    spectra -> neutral mass -> formulas -> top 20 -> [isomers of the 20] -> ranked list of 25

This is a design note, not policy, and nothing here is built. It decides where the isomers come from. Two sources were
on the table:

- **Lookup.** Read the *known isomers* of each formula: the structures a database of known molecules already lists
  under it.
- **Generate, then look up.** Generate isomers from the formula (exhaustively, under constraints, or with a
  spectrum-conditioned model), then use a database lookup to say which of them are known.

Every figure below is marked with its source: **(measured)** is measured for this note, with the records and scripts
in [pipeline/results/formula_to_isomer](../results/formula_to_isomer/README.md); **(legacy: path)** is read in a record of the archived
pipeline, paths relative to `legacy-pipeline/`; **(literature)** is published and cited. The new pipeline has no
candidate pool, mass windows or tiers; where the legacy pipeline's are named, it is to check one of its claims.

## Decisions and status (10 November 2026)

The user's decisions after reading this note, and what they fix. The stage is built to them in
[`pipeline/formula_to_isomer/`](../formula_to_isomer/README.md) (first `pipeline/isomers/`); the rest of the note is the
design discussion as written.

| question | decision |
|---|---|
| the next stage | lookup of known isomers, as recommended |
| molecules in no database | ignored for now: the loss is taken, no generation channel, the second experiment is not scheduled |
| the list of known structures | the legacy pipeline's list as it stands (PubChem of 26 October 2026, COCONUT of October 2026, the libraries' molecules); what belongs in it is decided later |
| charged entries (3.1 M) | filed under their formula with one hydrogen removed per positive charge and one added per negative; the stored structure is not edited; dropped if the result fails the formula stage's rules |
| isotope-labelled entries (113,641) | filed under the unlabelled formula, the labels stripped from the stored structure |
| the identity key | the competition's key (stereo removed, RDKit's canonical tautomer, InChIKey first block) computed once for every entry when the index is built |
| duplicates | one entry per competition key within a formula: the biologically annotated one, then the most cited; source flags merged |

What was checked before the build (in the session, on samples; the index's own record supersedes these when it
exists):

- **The hydrogen rule recovers what can be recovered.** Of the 45 dev answers that the list holds but the measurement
  did not find under their formula, it files 34 under the answer's formula, both test-like ones among them. The other
  11 hold arsenic, selenium, boron or silicon, or are permanent cations whose benchmark formula is itself charged; the
  formula stage enumerates neither.
- **The competition's key costs 5.0 ms a structure on this list**, not the 15 ms the legacy notes measured on COCONUT
  molecules: about 130 core-hours for the list. Half of that time is in the slowest 1 % of structures, which reach
  RDKit's tautomer limits. No exact shortcut was found: the enumerator's stereo options save nothing.
- **It differs from the list's own key for 3.6 % of entries** (3,150 sampled), more than the 1.6 % the legacy notes
  give for train.

What the build gave (measured; `build/formula_to_isomer/index/record.json`, the stage's first run
`pipeline/results/formula_to_isomer/recall_plain_top20_t{1,2}.json`, and [the recall page](../results/README.md) of the
time):

- **The index**: 90,476,057 structures under 2,857,800 formulas, from 93,003,451 entries. 2,172,063 were dropped
  (2,097,165 for an element outside the ten), 1,015,296 were filed with a shifted charge, 123,082 with labels
  stripped, and 355,331 were merged away as duplicates of a competition key. No key sits under two formulas.
- **The build cost 244 CPU-hours** (8.8 hours on 28 processes), not the 130 projected above. The box has 16 physical
  cores, so 28 processes share them and each runs slower; whether that is the whole gap was not measured. The
  competition's key differs from the list's own for 3.84 % of entries.
- **Recall is the formula stage's**: every dev molecule whose answer's formula is among its 20 has its answer among
  the candidates, by exact key (182 of 188 test-like; 1,642 of 2,146 in tier 1; 2,679 of 3,172 in tier 2). The lookup
  takes 4 to 7 seconds a tier.
- **Candidates per molecule**: median 2,803, 90th percentile 13,762 on the test-like slice.

**Decided and built later the same day (10 November 2026).**

| question | decision |
|---|---|
| the cut | the first N formulas *that have at least one known structure*, in the scorer's order (`llr` descending, then the formula key ascending); a formula without one is passed over and does not count toward N; a formula without a score is not ranked; exactly N, or every such formula when a molecule has fewer (open question 4) |
| N | `--top`, 20 by default; 50 and 100 measured beside it |
| the package | `pipeline/isomers/` became `pipeline/formula_to_isomer/`; the index was built under `build/isomers/index/` and moved to `build/formula_to_isomer/index/` |
| the interfaces | three stages, each writing its own directory and `record.json` and reading only the previous one's: the enumerator's `formulas/v1`, the scorer's `scores/v1` and this stage's `candidates/v1`. The scorer scores the formulas whose key is in the index's `formula_keys.npy`, passed to it by path, in full and never sampled; `pipeline/run.py` runs the three from a spectra file. The stage no longer reads the design measurement's shortlists |

**Decided on 12 November 2026: the cut by share is the default.** The stage gives each scored formula with a known
structure a posterior (its number of known structures times exp(4.8 × its score)) and hands on a formula while one of
its structures keeps a posterior of at least 1.4e-5, at most 100 formulas; the fixed cut of N stays as `--cut top`. At
the same number of candidates it hands on the answer's formula for 93.3 % of the evaluation datasets' fold molecules
against 83.2 % for the fixed 20, and with the ranking weights fitted on its lists no evaluation dataset reads lower
([pipeline/results/formula_to_isomer/posterior_cut.md](../results/formula_to_isomer/posterior_cut.md)). The rest of
this note describes the fixed cut, as decided on 10 November 2026.

What it gave (measured; `pipeline/results/formula_to_isomer/recall_top{20,50,100}_t{1,2}.json`, `cut_compare_t{1,2}.json`,
`scoring_cost_t{1,2}.json`):

- **Restricting the scorer is what makes the cut exact and affordable.** It scores 0.7 % of tier 1's enumerated
  formulas and 0.1 % of tier 2's: 28 and 44 CPU-seconds, at most 2 s a molecule, against 43 and 382 CPU-hours for
  every formula, nearly all of them above 900 Da. Every restricted score equals the full one bit for bit (301,037
  rows). No shortlist is estimated from a sample any more, which settles open question 5.
- **At 20 no answer of the first run is lost, and 212 (tier 1) and 244 (tier 2) are gained**: 182 → 185 of 188
  test-like, 1,642 → 1,854 of 2,146 in tier 1, 2,679 → 2,923 of 3,172 in tier 2, the estimated molecules included. On
  the molecules the first run read from unsampled scores, the session's figures below reproduce: the formula in the 20
  for 97.1 → 98.3 % of the test-like slice and 82.5 → 91.7 % of the GNPS uploads in a database.
- **Every molecule whose answer's formula is handed on has its answer among the candidates**, at 20, 50 and 100, on
  both tiers.
- **The field grows with the cut**: candidates per test-like molecule, median / 90th percentile, 3,828 / 15,822 at 20,
  4,826 / 16,259 at 50 and 6,224 / 16,292 at 100, with the answer among them for 98.4, 99.5 and 100 % of the slice.

## The recommendation

**Lookup. Take the isomers from what is known: a table of known structures indexed by molecular formula, built
offline, read once per shortlisted formula. Do not generate isomers as the source, and do not generate and then look
up. Keep generation out of this stage; it is a separate, later channel for molecules that no database lists, to be
built only if the second experiment below reopens it.**

Four measurements carry it.

1. **The lookup reaches the answer wherever a database lists it.** On the 188 test-like tier-1 molecules the answer is
   among the known isomers of its 20 formulas for **95.7 %** (180): the formula is in the 20 for 96.8 %, and the
   structure is listed under it for 98.9 %. Tier 2 reads 83.8 %, the GNPS uploads 79-80 % (measured). The losses are
   the formula stage's, not the lookup's.
2. **Generation cannot cover a formula.** A shortlisted formula of a test-like molecule has on the order of 10^18
   constitutional isomers and the 20 together 10^24 (extrapolated from 55 published counts, measured); the known
   isomers are a 10^-19 share of them. The competition's notebook can compute database keys for 1.8 million structures
   per molecule. Exhaustive generation followed by a lookup returns exactly the lookup's own answer, the known isomers,
   after enumerating everything else, and fits the notebook for **0 of 183** test-like molecules. A sampling generator
   followed by a lookup returns a subset of the known isomers. Either way, on a molecule a database lists, generation
   can only lose what the lookup had.
3. **The generators that exist do not find the structure.** With the true formula given, the best audited
   spectrum-conditioned generators put the exact structure first for 9-10 % of MassSpecGym test molecules and within
   their first ten for 12-13 %; on the same test set, ranking the known same-formula candidates puts it first for
   40 % and within 20 for 73-80 % (literature). The legacy pipeline ran four generators of this kind; the best
   reached 22 of its 1,010 no-database molecules, and all five submissions that added generated candidates scored
   below the best one without them (0.399-0.415 against 0.420), inside the board's noise (legacy, below).
4. **What the ranker then faces is the answer's own formula.** The 20 formulas bring a median 2,831 known isomers
   (79 with a biological annotation). The answer's formula is the first of the 20 with any known isomer for 85 % of
   the test-like molecules whose formula is in the 20, and its own known isomers are a median 904 (70 with a
   biological annotation) (measured). The legacy finding that the loss is among same-formula isomers survives the
   change from a mass window to a formula shortlist; the stage should hand the ranker formula-grouped candidates.

**What it does not reach.** A molecule no database lists has no known isomer to look up: the lookup's reach on the
test's third class is zero by definition. How much of the test that is is not known (below). Generation is the only
source for those molecules, and its expected yield is small: that is the trade the user has to price, and the second
experiment is what would reopen it.

### What the stage is

| | |
|---|---|
| input | per molecule, the 20 formulas of the scorer's order, with their ranks and scores |
| the table | every known structure filed under the formula of its neutral form, sorted by formula key; built offline once. The list measured here has 93.0 M structures and 2.78 M distinct formulas (measured) |
| a lookup | one binary search per formula; the 20 lookups of a molecule return a median 2,831 structures, 13,713 at the 90th percentile (measured, test-like) |
| output | per molecule and formula: the known isomers, each with its structure, the competition's identity key, the formula's rank, and what the table knows about it (which sources list it, literature counts) |
| not in this stage | a mass window (the formula stage already spent the mass), a source filter (the source is a column for the ranker; see the alternatives), any generated structure, any ranking |

Two things the measurement says the index must do. **File each structure under its neutral form**: 2 test-like and 38
tier-2 answers are in the table but not under their formula. For 37 of the 40 the table holds a charged form (a
carboxylate, a protonated amine, a cation) or an element outside the ten where the benchmark holds the neutral
molecule; 3 are isotope-labelled copies (measured). And
**key the lookup by the formula stage's `uint64` formula key**, so that a lookup is an integer compare on a sorted
column and the 93 M-row scan that this note's measurement needed (526 s on 28 processes for the formulas, once) never
runs in a notebook.

## Reach: how often the answer is among the known isomers

The hidden test's three classes are: public reference spectra exist; in PubChem or COCONUT but no spectra; not in
PubChem. The dev tiers approximate them by where each molecule is listed once its own library entry is set aside
(legacy: `benchmark/README.md`, the conditions made by hiding; `results/pool/README.md`). The formula scorer reads no
reference spectra, so classes 1 and 2 differ for this stage only in which molecules they contain.

| dev set, as a stand-in for | molecules | answer's formula in the 20 | listed under it | **reach of the lookup** | legacy mass window, for comparison |
|---|---:|---:|---:|---:|---:|
| **classes 1 and 2**: tier 1, test-like (Enveda NP examples, TIMS-Bench; all in PubChem, 99.5 % in COCONUT) | 188 | 96.8 % | 98.9 % | **95.7 %** | 98.9 % |
| class 2, well annotated: tier 1 GNPS uploads in COCONUT or a biological source | 706 | 80.7 % | 99.3 % | **80.3 %** | 97.0 % |
| class 2, PubChem only: tier 1 GNPS uploads | 242 | 78.9 % | 100 % | **78.9 %** | 95.9 % |
| classes 1 and 2, off-instrument: tier 2 (all in COCONUT) | 3,172 | 84.5 % | 98.8 % | **83.8 %** | 97.1 % |
| **class 3**: tier 1 GNPS uploads in neither PubChem nor COCONUT | 1,010 | 69.2 % | listed only by the library that measured it | **0 by definition** | 0 by definition |

All measured ([results](../results/formula_to_isomer/README.md), "Reach"). Readings:

- **The test-like slice is the one to trust**, as on the formula stage's own page: the GNPS uploads carry precursors
  10-20 ppm off and tier 2 is off-instrument. By mass band the test-like reach is 98.6 % at 157-300 Da, 96.3 % at
  300-500, 87.0 % at 500-700 (23 molecules), and 5 of 6 and 5 of 5 above.
- **The cut at 20 is what the reach costs.** Six test-like answers are lost at the formula cut and two at the index
  (the charge states above). The legacy mass window held the answer for 98.9 % of the same molecules: selecting by 20
  formulas instead of by mass costs 3.2 points of reach on the test-like slice and 13.3 on tier 2. The cut was
  decided and is not re-tuned here; the reach at smaller cuts is 79.3 / 88.3 / 89.9 / 93.1 / 95.7 % at k = 1, 3, 5,
  10, 20.
- **Class 3 is the formula stage's 69.2 % and nothing more.** For 699 of the 1,010 the right formula is handed on and
  no source has the structure. That figure is the ceiling of any generator on this group, and the group is one
  combinatorial chemistry (products of the GNPS multiplex synthesis program, mostly bile-acid esters and amides;
  legacy: `benchmark/README.md`, "What the class-3 proxy is"), not the test's third class in general.

**The hidden test's mix is not known, and nothing in the archive measures it.** The host withholds it
(`other_data.md` section 3: "the mix is hidden"). What the legacy pipeline has is inference from public-board
differences, each assuming that dev scores per class transfer to the test: about 0.16-0.19 of the test is found by
library search at all (legacy: `results/kaggle/README.md`, "What v2 and v3 say about the hidden test"); 0.26-0.30 is
class 2 with a well-annotated answer and 0.1-0.2 class 2 in PubChem only, the latter inside the board's 0.03 noise
(same file); and "about a third" class 3 is the remainder, stated without arithmetic and used as a grid of 0.1 to 0.37
(legacy: `results/rankers/class3/README.md`; `rankers/class3/read.py`). The one direct probe of class 3, adding the
multiplex program's 72,256 structures, moved the board from 0.404 to 0.401 (legacy: `results/kaggle/submissions.csv`,
v16 and v17).

So the stage's recall on the test is (1 − p3) × 95.7 % if the test-like slice stands for classes 1 and 2: **86 %, 77 %
and 64 %** at a class-3 share of 0.1, 0.2 and 0.33. Which share to assume is the user's decision (open question 1).

## The field: how many known isomers the 20 formulas have

Median / 90th percentile per molecule, the answer's own entries left out (measured; [results](../results/formula_to_isomer/README.md),
"The field"). "Biological" is the 1.1 M structures in COCONUT, a spectral library, or a PubChem record with an
organism or pathway link or a metabolite-database identifier; "all" adds the rest of PubChem.

| set | known isomers of the 20, all | biological | of the 20 formulas, how many have a known isomer (all / biological) | known isomers of the answer's formula, all | biological | legacy mass window |
|---|---:|---:|---:|---:|---:|---:|
| tier 1, test-like | 2,831 / 13,713 | 79 / 210 | 10.5 / 3 | 904 / 9,596 | 70 / 181 | 3,408 / 10,944 |
| tier 2 | 2,470 / 11,961 | 55 / 240 | 9 / 3 | 891 / 7,197 | 40 / 213 | 3,218 / 9,806 |

| test-like, by mass band (Da) | molecules | known isomers of the 20, all | biological | of the answer's formula, all | biological | legacy mass window |
|---|---:|---:|---:|---:|---:|---:|
| 157-300 | 72 | 6,326 / 18,060 | 111 / 200 | 3,136 / 13,908 | 96 / 176 | 4,236 / 15,242 |
| 300-500 | 82 | 2,959 / 10,088 | 88 / 266 | 832 / 5,793 | 76 / 226 | 4,233 / 8,198 |
| 500-700 | 23 | 256 / 794 | 21 / 116 | 91 / 264 | 21 / 116 | 810 / 1,142 |
| 700-900 | 6 | 61 / 180 | 5 / 17 | 38 / 55 | 5 / 14 | 229 / 288 |
| 900-1,200 | 5 | 42 / 95 | 18 / 23 | 35 / 53 | 18 / 23 | 72 / 111 |

- **The shortlist does not thin the field.** The 20 formulas' known isomers are as many as the legacy window's
  entries (median ratio 1.05 on the test-like slice, 0.98 on tier 2), and 85 % of the window's entries carry one of
  the 20. Half of the 20 formulas have no known isomer at all (10.5 of 20 have one; 3 have a biological one), and the
  few that are populated hold nearly everything the mass window held.
- **In the biological sources the mass nearly fixes the formula; in PubChem it does not.** Of the biological entries
  within 5 ppm of a test-like molecule a median 89 % carry the answer's formula; of all entries in the legacy window,
  43 %. What the formula shortlist separates is mostly PubChem-only structures of other formulas.
- **The order does the work a filter cannot.** When the answer's formula is in the 20, it is the first formula with
  any known isomer for 85.2 % of test-like molecules (72.8 % on tier 2), and the formulas ranked above it carry a
  median of 0 known isomers (90th percentile 38). Read in formula order, the field in front of the answer is its own
  formula's isomers: 904, a quarter of the mass window.
- **The legacy crowding claim holds, restated.** The claim was that a median 99.6 % of the window rows *ranked above*
  a deeply missed answer carry the answer's own formula, so a perfect formula oracle would recover 4 of 48 (legacy:
  `results/rankers/formula/README.md`, read; `phase1.json` checked by a reader). That is a statement about the legacy
  ranker's order on 48 CASMI molecules and was not re-derived, since it needs that ranker. What is measured here is
  the field itself: the answer's formula holds a median 42.6 % of the legacy window's entries and 43.6 % of the 20's
  isomers. The formula-level evidence clears away at most the other half, most of which the legacy rankers already
  ranked below the answer (the leader above a missed answer is a same-formula isomer in about nine losses of ten:
  legacy `results/gap/anatomy/README.md`; 29 of 30 on the Enveda slice, `results/gap2/npanatomy/README.md`, read).
  **Crowding inside the answer's formula is the constraint, with a formula shortlist as with a mass window.**

## Generation: what it would take

**The counts.** No exact count of constitutional isomers is published above 18 heavy atoms; the median test-like
answer has 24 and the median tier-1 answer 32. Fitting the 55 published exact counts at 10-18 heavy atoms (Surge,
MAYGEN and OMG/MOLGEN tables) gives log10(isomers) = −5.89 + 0.94 × heavy atoms + 0.52 × RDBE (R² 0.90, residual
0.7), about nine times more isomers per added heavy atom (measured: `isomer_counts.json`; the counts are literature,
transcribed by a reader from the papers' tables and matching the eight the legacy notes hold). Read at the
shortlisted formulas, as orders of magnitude and no better, since counts grow faster than this line:

| test-like, by mass band (Da) | answer's heavy atoms (median) | isomers of the answer's formula | of the median shortlisted formula | of the smallest of the 20 | of the 20 together |
|---|---:|---:|---:|---:|---:|
| 157-300 | 18 | 10^15 | 10^11 | 10^8.5 | 10^17 |
| 300-500 | 28 | 10^25 | 10^21 | 10^17 | 10^28 |
| 500-700 | 42 | 10^40 | 10^37 | 10^27 | 10^47 |
| 700-900 | 56 | 10^56 | 10^55 | 10^42 | 10^67 |

**What a notebook can do with them.** The limit is not generating but keying: a generated structure can only be
looked up, deduplicated or scored once it has a database key. At 5,500 InChIKeys a second per core (legacy:
`research_notes/Candidate molecule pool generation/enumeration_combinatorial.md`, measured on this box; the
competition's own tautomer-canonical key runs at 65 a second), 9 hours on 4 vCPUs key 7.1 × 10^8 structures: 1.8
million per molecule for 400 molecules, 89,000 per formula. The 20 formulas fit that budget for 0 % of test-like
molecules, 0.1 % of tier 1 and 0.3 % of tier 2 (measured). Even the lightest band is ten orders short.

**The generators, and whether they are allowed** (literature, collected by a reader from the primary sources, with
`other_data.md` section 3 for the rulings):

| kind | what exists | permitted | what the benchmarks say |
|---|---|---|---|
| exhaustive | **Surge** (Apache-2.0, C, 7-22 M structures a second generation only); MAYGEN (MIT, Java, 0.03-0.1 M a second); MOLGEN (closed) | Surge and MAYGEN yes | Complete, and practical to about 13-16 heavy atoms: 10^9 to 10^12 isomers for the 30 natural-product formulas of Surge's Table 1, the largest taking 63 hours ([Surge](https://doi.org/10.1186/s13321-022-00604-9), [MAYGEN](https://doi.org/10.1186/s13321-021-00529-9)) |
| constrained | Surge's ring and bond filters and badlists; prescribed substructures in OMG (AGPL-3.0, 2012) and MOLGEN | Surge yes | The filters remove 3-65 % on natural-product formulas, not orders of magnitude (Surge, Table 2). Prescribed substructures do: phenylalanine's 277,810,163 isomers fall to 76,247 with a benzene ring given and to 26 with larger fragments; cholic acid's more than 2 × 10^9 to 334 with one fragment that is most of the molecule ([OMG](https://doi.org/10.1186/1758-2946-4-21)). MOLGEN's CASMI 2012 entries cut 10^8 to 4-1,295 with hand-picked substructures the authors call "close to a best case scenario", and one wrong substructure lost the answer ([Meringer and Schymanski 2013](https://doi.org/10.3390/metabo3020440)) |
| spectrum-conditioned | **FRIGID** (Apache-2.0, MassSpecGym-trained), **DiffMS** (MIT), MS-GPT, MADGEN, FOAM, MS-BART; MSNovelist (needs SIRIUS and CSI:FingerID) | FRIGID, DiffMS, and the MassSpecGym tracks of MADGEN and FOAM yes; MSNovelist and every NIST-trained checkpoint no; MS-GPT's and the test-time-tuning model's assets unclear | Exact structure with the true formula given, MassSpecGym, first / within ten: FRIGID 9.05 / 12.23 %, MS-GPT 10.22 / 13.21 %, DiffMS 2.30 / 4.25 %. On the natural-product set NPLIB1: 14-17 % / 25-28 %. With no formula given, 1 % or less. Cost on an RTX 6000 Ada: FRIGID 6.6 s a spectrum, 41 s with refinement; DiffMS 131 s ([FRIGID](https://arxiv.org/abs/2604.16648), [MS-GPT](https://arxiv.org/abs/2607.23607), [DiffMS](https://arxiv.org/abs/2502.09571), audited in [MassSpecGym in the Wild](https://arxiv.org/abs/2606.19624)) |

The audit matters for reading older numbers: FRIGID's 9.05 % replaced a published 18.29 % and MS-GPT's 10.22 % a
published 23.9 %, after test-informed training data and a batching bug were found (legacy:
`results/dn15/literature/README.md`, read; the same figures in the reader's pass). No public generator is trained on
timsTOF spectra or on more than two of the test's ten adducts. The retrieval figures in the recommendation flatter
well-known molecules in their turn: on that test set PubChem's default order, with no spectrum, puts the answer first
for 50 % (same audit).

**What makes enumeration tractable, and its price.** Only a prescribed substructure that covers most of the molecule
buys the eight or more orders of magnitude needed, and it must be right: nothing published derives such substructures
from MS/MS automatically for molecules of this size, and a wrong one removes the answer (the MOLGEN entry above). The
honest form of that constraint is a known relative, which is what the legacy generators used; the recall it costs is
everything not near a known relative, which is the population generation was wanted for.

**What the legacy pipeline already tried.** Its refactor note says no formula → structure generator exists. That is
out of date in one respect: one was built and several spectrum → structure models were run. None paid.

| what | how it generates | reach on the 2,146 dev molecules | on the 1,010 in no database | effect | record |
|---|---|---:|---:|---|---|
| biotransformation edits of library relatives (the class-3 channel) | structure → structure, 134 edits | 235 | 15 | class-3 MRR +0.045; board estimate −0.004 to +0.008; on the board 0.399 against 0.404, and 0.414 against 0.420 | legacy: `results/rankers/class3/README.md`, `results/kaggle/submissions.csv` (v19, v22) |
| **formula beam** (dn15) | **formula → structure**: the 3 best of 32 formulas by mass, built up from 29 small blocks, 18,000 joins a query | 1 new | 0 | MRR −0.036; a ranking change rode with it, so not an isolated reading; the answer's formula was among its 3 for 218 of the 1,010 | legacy: `results/dn15/formula/README.md`, `ASSESSMENT.md`, read |
| fragment assembly, learned completion, rewiring and guided search (dn15, 14 more arms) | recombining or rewiring known relatives under the measured mass | up to 304 new | up to 129 | the arms that reached answers worsened every class-1 and class-2 cost point; "coverage gains substantially exceed scored gains" | legacy: `results/rounds/dn15.md`, `results/dn15/manager/` |
| MARLIN, released and with our encoder | spectrum → structure, no relative | 50 (clean arm) | 3, none new | board estimate −0.002; 53 s a molecule on a T4 at 128 decodes | git tag `archive/lab/c3x-pretrained`, `results/c3x/pretrained/README.md`, read |
| FRIGID with query-side formula hypotheses | formula- and spectrum-conditioned | 7 of 127 run, then cut for budget | 0 | not read further | same record |
| our own spectrum-conditioned decoder | spectrum embedding → structure | 227, 83 of the 171 Enveda examples | 22 | 214 of the 227 have a training structure at Tanimoto ≥ 0.7; board estimate −0.001 to 0.000; 1.2 s a molecule on a T4 | git tag `archive/lab/c3x-ownmodel`, `results/c3x/ownmodel/README.md`, read |
| generated libraries added as candidates (MINE 2.0, DeepMet, SwissLipids, a 67 M NP-like set) | offline, unconditioned | 95, 72, 3, 121 | 0, 16, 0, 34 | board estimates −0.003, −0.004, 0.000, −0.004; the 67 M set scored 0.407 against 0.414 | git tags `archive/lab/c3x-virtual`, `archive/lab/c3x-np67` (not in this checkout; read by a reader) |

Two cautions on the legacy claims. The refactor note's price of "about 0.0015 of board score per added candidate" is
a derivation that assumes class 1 pays half of class 2's cost, not a measurement (legacy:
`research_notes/Candidate molecule pool generation/competition_rules_budget.md`). And every board difference above is
inside the 0.03 the legacy pipeline treats as the public board's noise: the generators were never shown to lose on
the board, only never to win.

**What the new formula stage changes for generation.** The published accuracies assume the true formula, and the
legacy formula beam had it among its three for 22 % of the hard molecules. The new shortlist has it first for 79.8 %
of test-like molecules and 32.6 % of the no-database group, and in the 20 for 96.8 % and 69.2 % (measured). A
formula-conditioned generator would start from a much better place than any the legacy pipeline ran. That is the one
reason to keep the question open, and the second experiment is sized to test it.

## Ranking what the stage hands on

The legacy rankers were built for candidates selected by a mass window; here is what each needs, what it measured on
same-formula isomers, and what a formula-selected field changes. Costs are from the legacy Kaggle run of 400
placeholder molecules (legacy: `results/kaggle/v16/timing.json`, total 5,790 s checked; the breakdown read by a reader).

| ranker or scorer | needs per candidate | a known isomer | a generated structure | on same-formula isomers | cost |
|---|---|---|---|---|---|
| **contrastive spectrum/structure ranker** (`final30`) | a SMILES | yes | yes | within-formula AUC 0.92 (tier 2, 3,017 molecules, first 100; legacy: `results/rankers/adductfit/stage1.json`, checked); within-formula MRR 0.65 on dev molecules in a biological source, 0.59 on tier 2 (legacy: `results/rankers/frag3/report_top300_dev.json`) | 0.33 ms a candidate on Kaggle |
| documentation prior (PubMed and patent counts) | the table's counts | yes | no: counts are 0 | not a spectrum reading; with the source factor below it is what keeps PubChem-only candidates from swamping the rest | a lookup |
| bond-cut fragment scorer (`frag2`, 22 columns) | a SMILES and the spectra | yes | yes | AUC 0.76-0.79; its ranks and gaps are already taken within a formula group | about 1 ms |
| GLACIER simulated spectra | a SMILES | yes | yes | AUC 0.77-0.94 depending on the set; [M+H]+ and [M+Na]+ only, 0.70 in negative mode (legacy: `results/rankers/glacier2/`, `iceberg/alone.json`) | 108-129 ms a simulation: 70 % of the legacy notebook's run time at 94 simulations a molecule |
| ICEBERG, ISDB (CFM-ID 4), MIST | a SMILES; ISDB an index of 150,117 precomputed structures | ISDB only where indexed | ISDB no | AUC 0.81-0.92, 0.77, MRR 0.56; none adopted | 43 ms; a lookup; 0.3 s a molecule |
| re-ranker trees (the champion, 92 features) | a row of the mass-window list: its position, z-score and margin in the window, window size, mass error, source flags | only after its features are redefined | the legacy pipeline scored these with a separate 34-feature model and fixed insertion slots | class-2 MRR 0.88 on dev molecules in a biological source; for molecules in PubChem only, 0.56-0.59 once the answer is treated as the PubChem-only entry it would be on the test, 0.82 while it keeps its library flag (legacy: `results/gap/crossfit2/screen.md`, read; `results/rankers/regroup/README.md`) | 92 s |

- **Training.** The contrastive ranker saw 16 hard negatives per positive in the last tenth of training, drawn from
  the biological sources within ±5 ppm of the molecule's mass, half of them library molecules, with no formula
  condition (legacy: `ranker/negatives.py`, `ranker/README.md`). No condition was needed: among the biological
  entries within 5 ppm of a test-like molecule a median 89 % carry the answer's formula (measured), so it was in
  effect trained against same-formula isomers of the biological sources. What it has not learned is the PubChem-only
  isomers: variants trained with them recovered 7-11 % of what they cost and were not adopted (legacy:
  `results/ranker/README.md`).
- **It does not hold up in a crowded field.** Alone on the biological sources (a median 49 candidates) it scores MRR
  0.587 and puts 88 % of answers in the first 25; with all of PubChem in the window (median 3,120) it scores 0.218
  (legacy: `results/merge/tierb/experiments.json`, the first checked, the second by a reader). Multiplying PubChem-only
  candidates' scores by 0.6 bought that back at a cost of 0.002 (legacy: `results/merge/tierb/README.md`). The known
  isomers of the answer's formula are a field of the same size: 904, of which 70 biological.
- **What the champion's trees learned is mostly the window.** The candidate's position in the first-stage order holds
  57 % of their gain (legacy: `results/gap/final/fit.json`). Position, z-score, margin, window size and the 1e-5 Da
  "formula group" are all defined on the mass window and its order, and mass error is no longer a property of a
  candidate once the formula is chosen.
- **Simulation has to stay scoped.** At Kaggle's speed, simulating the answer's formula's known isomers is 100 s a
  molecule at the median and 11 hours for the test; its biological isomers, 8 s and under an hour.

What would have to change, in order of necessity:

1. **The first-stage order** becomes the formula's rank, then the contrastive score with the source factor and
   documentation prior within the formula, and the cut for the expensive scorers is taken on that order.
2. **The window features** are redefined on the formula group (rank, z-score and margin within the formula; the
   group's size; the formula's rank and score from the formula stage), and the trees are refitted on formula-selected
   lists. The legacy test of formula columns as tree features found nothing (−0.0016; legacy:
   `results/rankers/formula/README.md`), so the gain to expect is from the order and the scoping, not from the columns.
3. **The contrastive ranker's negatives** become the known isomers of the positive's formula from every source, the
   field it will serve. This is the retraining the measurements point at and the one item here that needs a GPU.
4. **Generated structures**, if they ever come, need their own calibration: no counts, no source, and the legacy
   pipeline's evidence that the frozen features misrank them.

## The trade-off, in one table

Reach is on the test-like slice for molecules a database lists, and the best published first-ten rate for the rest.

| design | reach, molecule listed in a database | reach, molecule in no database | candidates per molecule | notebook cost | verdict |
|---|---:|---:|---:|---|---|
| **lookup** | **95.7 %** (measured) | 0 | 2,831 median (measured) | seconds | **recommended** |
| generate exhaustively, then look up | 95.7 % where it fits: 0 % of molecules (measured) | the same | 10^24 | 10^18 times the budget | impossible |
| sample with a generator, then keep what the lookup confirms | at most the generator's rate: 12-13 %, NPLIB1 25-28 % (literature) | 0: nothing unlisted survives the lookup | tens | 7-41 s a spectrum on a large GPU | dominated by lookup |
| sample with a generator, keep everything, flag the known | 12-28 % | 12-28 % at best; the legacy's conditioned generators reached 0-2 % of the no-database group, its recombination arms up to 13 % with one in nine of those ranked into the list | 10-100 | the same | loses unless the test is mostly unlisted (below) |
| **lookup, plus a gated generation channel** | 95.7 % less the insertion cost (0.002-0.015 MRR per class in the legacy runs) | the generator's rate | 2,831 plus a few | the generator's | **later, only if the second experiment passes** |

Generation as the only source beats the lookup when its reach exceeds 95.7 % × (1 − p3): at the best audited
first-ten rate of 13 % that needs **more than 86 % of the test to be outside every database**, and 71 % at NPLIB1's
28 %. No reading of the board puts class 3 near that. As an addition to the lookup, the most a generator can add is
p3 × (the formula stage's 69-97 %) × (its first-25 rate): about +0.03 MRR at a class-3 share of one third, the
formula in hand and a 10 % first-place rate, before the insertion cost, and at the edge of what the board can show.

## How the stage extends the recall chain

[pipeline/results/README.md](../results/README.md) follows the answer through the stages: its formula enumerated,
then ranked within the first k. This stage adds one column, its recall at its cut, and the ranker after it adds the
hit@k of the final order. Same conventions: the denominator is every molecule of the set, and a molecule lost at an
earlier stage is a miss at every later one.

| set | molecules | formula enumerated | formula in the 20 | **answer among the known isomers of the 20** | hit@1 | @5 | @25 | @100 | @300 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| tier 1, test-like | 188 | 100.0 % | 96.8 % | **95.7 %** | the ranker's, from the first experiment | | | | |
| tier 1, GNPS uploads in a database | 948 | 98.0 % | 80.3 % | **80.0 %** | | | | | |
| tier 2 | 3,172 | 99.1 % | 84.5 % | **83.8 %** | | | | | |
| tier 1, GNPS uploads in no database (the class-3 reading) | 1,010 | 90.5 % | 69.2 % | **0** | | | | | |

(Measured; the 948 are the 706 and 242 of the reach table.) Two conventions the stage's record has to fix. **The class-3 reading hides the library's own entries**, so that a
molecule in no database is a miss of the lookup and never a hit through the library that measured it. And **the
formula-in-the-20 column is read from full scores where they exist**: the page today reads 97.3 % (183) for the
test-like slice, because it scales a large table's rank from a sample of 10,000; scored in full, one 810 Da answer
moves from an estimated rank 9 to 25 (measured).

## Alternatives considered

- **Generate exhaustively, then look up.** Returns the lookup's own answer at 10^18 times the notebook's budget.
- **Enumerate under constraints.** The filters a tool applies blind remove at most two thirds; the substructure
  prescriptions that remove enough have to be near-complete and right, and nothing derives them from MS/MS. Lost on
  the published evidence and on the legacy formula beam.
- **A spectrum-conditioned generator as the source**, with or without a lookup behind it. Lost on reach: 12-28 %
  within ten against 95.7 %, on the same information.
- **Lookup and generation in one list now.** Deferred, not rejected: the legacy pipeline's five submissions of it
  scored below its best without, the stage is useful without it, and the question it turns on (how much of the test
  is unlisted) is not answerable from here.
- **Only the biological sources.** They hold 99.5 % of the test-like answers and make the field 79 instead of 2,831;
  the legacy board read all of PubChem behind a prior above the biological sources alone, inside its noise (0.243
  against 0.233; legacy: `results/kaggle/submissions.csv`, v4 and v5), and the test's second class is defined on
  PubChem. The stage hands on everything with the source as a column; the choice stays with the ranker.
- **Selecting by mass instead of by the 20 formulas.** Not on the table: the hand-off is decided. Its measured price
  is the 3.2 points of test-like reach above, for a field of the same size.

## Open questions for the user

1. **What share of the test to assume is in no database.** It decides whether the generation channel is worth a GPU
   and a week. The archive's figures are 0.1 to 0.37, inferred or assumed, never measured. At 0.1 the stage's ceiling
   is 86 % and generation's best case is about +0.01 MRR; at 0.33 they are 64 % and about +0.03.
2. **Which sources the table lists, and as of when.** The list measured here is the legacy pipeline's: PubChem's dump
   of 26 October 2026, COCONUT of October 2026 and the libraries' molecules (legacy: `pool/`, `data/*/SOURCE.md`).
   Rebuild it for this stage as a formula index (the neutral-form rule, the formula key), or first decide what belongs
   in it?
3. **Whether the first experiment may rank with the archived contrastive ranker.** `pipeline/` imports nothing from
   `legacy-pipeline/`. The experiment needs a ranker that exists; the archived one can be run from a checkout of
   `c7c1be7`, as the formula scorer's comparison with the legacy scorer was.
4. **Half of the 20 formulas have no known isomer.** With lookup as the source those slots return nothing. The cut
   is decided and this note does not re-tune it; it is flagged because the 3.2 points of reach it costs against a
   mass selection are spent there. **Measured since:** counting only the formulas that carry a known structure toward
   the 20 fills those slots and gains on every set without losing an answer the lookup could return (see "Measured
   after the note"). Recommended, not yet decided. **Decided since**: see "Decisions and status".
5. **Exact shortlists for the large tables.** Tier 2 from 700 Da (198 molecules) and five tier-1 molecules above
   900 Da are estimated, as described below. Scoring tier 2's 700-900 Da tables in full is about 8 CPU-hours; above
   900 Da about 470. The first is worth doing if tier 2's high-mass rows are to be trusted to a point. **Settled
   since**: the scorer scores every formula with a known structure in full, which is all the lookup needs ("Decisions
   and status").

## The first experiment

**Build the lookup and read the chain to hit@k with the legacy ranker unchanged.** It needs no GPU and no training.

1. Build the formula index from the list of known structures: neutral-form formulas, the formula key, sorted; the
   stage as `pipeline/isomers/` (now `pipeline/formula_to_isomer/`), writing per molecule the known isomers of its 20
   formulas.
2. Rank each molecule's candidates three ways with the frozen `final30` contrastive ranker, the documentation prior
   and the 0.6 factor on PubChem-only candidates: (a) by formula rank, then by score within the formula; (b) by score
   over all 20 formulas' isomers at once; (c) by score over the legacy mass window, the baseline.
3. Read, per set and paired by molecule: the stage's recall, hit@1, 5, 25, 100 and 300, MRR@25, and the rank of the
   answer within its own formula.

What would confirm the design: (a) or (b) within the paired interval of (c) on MRR@25 for the molecules both reach,
and hit@300 short of (c) by the formula cut's six test-like molecules and no more. What would refute it: a
formula-selected list that ranks worse than the mass window with the same ranker beyond what the lost reach
explains, which would mean the selection itself hurts and the hand-off needs another look. What it tells us either
way: the hit@k columns of the chain, whether formula order (a) or a flat order (b) is the first stage to build on,
and the within-formula rank distribution that the retraining in "Ranking" has to move.

**The second experiment, which would reopen generation** (needs a GPU, so it needs approval): one permitted
formula-conditioned generator, FRIGID with its MassSpecGym weights, given the stage's formulas in order, on the 699
no-database molecules whose formula is in the 20 and on the 188 test-like molecules with their structures hidden
from it. Read the answers reached within 100 candidates and their rank under the frozen ranker. The bar, set before
the run: reach above 10 % of the no-database molecules with the answer in the first 25 for half of those, at a cost
on the listed molecules under 0.005 MRR. That is three times the best legacy arm, which put 15 of the 1,010 answers
into its lists. The no-database group is one synthetic chemistry, so the same reading on the test-like molecules says
whether a pass transfers to natural products. Below the bar, generation stays closed for this competition.

## Measured after the note: the formula cut, the scorer's failures, new formulas (10 November 2026)

Three readings made after the note was written, at the user's request. Tier 1 is read without the final held-out
slice. They are marked **(session)**: measured in a working session from the stages' build outputs
(`build/formula/scores/`, `build/isomers/`, `build/pool/`) with scripts that are not in the repository, so unlike the
**(measured)** figures they cannot be reproduced from this checkout.

### Count only formulas with a known structure toward the 20 (recommended)

Half of the 20 formulas carry no known structure (open question 4), and a lookup returns nothing for them. The
alternative is to hand on the 20 best-scored formulas among those that carry at least one structure of the list (any
source; the entries the reach table counts) and skip the rest. The scorer is unchanged; only what counts toward the
20 changes. The table covers the tier-1 molecules whose answer's formula is enumerated and scored, less those whose
table was scored on a sample (14 test-like, 10 and 17 GNPS) (session):

| set | molecules | answer's formula first: now → populated cut | in the 20: now → populated cut | gained / lost | structures the 20 return, median (the answer's own entries counted) |
|---|---:|---:|---:|---:|---:|
| tier 1, test-like | 174 | 80.5 → 83.3 % | 97.1 → 98.3 % | +2 / −0 | 3,257 → 4,085 |
| tier 1, GNPS uploads in a database | 919 | 45.2 → 47.8 % | 82.5 → 91.7 % | +85 / −0 | 2,837 → 4,071 |
| tier 1, GNPS uploads in no database | 886 | 36.5 → 40.1 % | 77.9 → 90.5 % | +112 / −0 | 455 → 683 |

- **It cannot lose an answer the lookup could return.** When the answer's formula carries a known structure, its rank
  among such formulas is never worse than its rank among all of them, and a formula without one returns nothing. The
  no-database row reads the formula only: for 1,006 of those 1,010 answers the formula is carried by other structures
  in PubChem or COCONUT (below), so the cut hands on the right formula more often, but the lookup still cannot return
  the structure.
- **What it recovers is mostly the scorer's known weakness**, the hetero-rich answers (below). Among the GNPS uploads
  in a database, the hetero-rich answers in the 20 go from 54 to 74 %; famotidine moves from 30 to 6, isopimpinellin
  from 30 to 17. Many of the formulas that outrank such answers carry no known structure.
- **The price is a larger field**: a quarter more structures on the test-like slice, 43 % more for the GNPS uploads
  in a database and double for the hetero-rich molecules, in a stage whose constraint is crowding.
- **It ties the cut to the list.** A generation channel, if one is ever built, has to take the scorer's own top
  formulas: a formula no structure carries is where an unlisted molecule with a new formula sits (below).

### The formula scorer's failures, and four fixes tried and rejected

Where the answer's formula misses the 20 in tier 1, with ranks from the isomer measurement's full scores (session).
A miss that is ranked out is assigned a cause by comparing the answer's score with the 20th formula's and splitting
the gap peak by peak. **Coverage** is peaks the rival explains and the answer does not. **Density** is peaks both
explain where the answer's ions are denser, so its match is likelier by chance. **Deviation** is peaks both explain
where the answer's match lies further off-centre. The largest part names the cause. Density is called "hetero-rich"
below because those are the formulas it hits.

| | test-like (188) | GNPS uploads in a database (948) | GNPS uploads in no database (1,010) |
|---|---:|---:|---:|
| formula in the 20 | 182 | 761 | 699 |
| not enumerated: precursor 11-20 ppm off | 0 | 18 | 96 |
| not enumerated: contains silicon | 0 | 1 | 0 |
| no usable spectrum (no fragment reaches 1 % of the base peak) | 0 | 0 | 11 |
| ranked out: hetero-rich formula (density) | 1 | 136 | 20 |
| ranked out: fragment masses off (coverage or deviation) | 5 | 32 | 184 |

- **The six test-like misses** each have their own cause:
  - Trazodone (rank 130): a one-peak [M+Na]+ spectrum counts as much as a 19-peak [M+H]+ one.
  - Vinblastine (25): a near-tie in a 38,968-formula table.
  - Isopimpinellin (30): successive methyl-radical losses leave fragments more unsaturated than the scorer's hydrogen
    floor allows.
  - Famotidine (30) and penitrem A (229): N7S3 and Cl make the answer's ion space dense.
  - Aripiprazole (318): a formate adduct's [M−H]− and its isotope peaks are counted as fragments, and the [M−H]− peak
    itself is recorded 6 mDa off.

  Four of the six carry Cl or S. The 13 test-like molecules with any of Cl, Br, F, I, P or S have the formula first
  for 23 % and in the 20 for 69 %; the 175 with only C, H, N and O have 84 % and 99 %.
- **The GNPS misses are mostly the uploads.**
  - Hetero-rich (156) are mostly drugs and other synthetics: 50 % carry P or S, against 3 % of the successes, and
    38 % a halogen, against 7 %.
  - Fragment masses off (216, 184 in the no-database group): tripling the tolerance raises the answer's explained
    intensity from 0.44 to 0.87, against 0.89 to 0.94 for the 20th formula, so the unexplained peaks are the answer's
    fragments recorded 5-15 mDa off. Recalibrating each spectrum by its precursor's error repairs 15 of 128.
- **Ruled out as general causes:**
  - Implausible rivals: the Seven Golden Rules' element ratios recover 34 of 362 misses and move first place by
    0.5-1.6 points.
  - Isotope peaks of explained fragments: 0.2 of 93 units of unexplained intensity.
  - Background ions recurring across molecules: 5 % of the unexplained intensity.
  - The hydrogen floor beyond isopimpinellin: 18 molecules lose more than 10 % of their intensity to it.

The four fixes the test-like misses suggested, each measured as a counterfactual. Tier 1 counts unsampled molecules,
and each counterfactual reproduces the stored ranks exactly at its baseline. Tier 2 counts 3,140 molecules with ranks
scaled for sampled tables, and the stored scores are reproduced to 3 × 10⁻⁷ with every rank (session).

| fix | tier 1, test-like (174) | tier 1, GNPS in a database (919) | tier 2 | verdict |
|---|---|---|---|---|
| 1. weaken the density term (by 0.1-0.2 × log of the ion count) | hetero-rich answers do not move; C/H/N/O-only answers in the 20 99 → 98 % | hetero-rich in the 20 54 → 55 %; C/H/N/O-only answers of the no-database group 79 → 74 % | not run | a single setting cannot do it; an element-aware chance model would be new work |
| 2. weight spectra by their number of usable peaks instead of equally | first 80.5 → 82.8 % (+6/−2, p = 0.29); in the 20 +1 (trazodone 130 → 20) | first +18/−11 (p = 0.26), in the 20 +12/−4 (p = 0.08) | first 58.3 → 57.7 % (+89/−107, p = 0.22), in the 20 85.3 → 85.0 % (+40/−51); by 1/Σw² instead, first 57.3 % (+89/−121, p = 0.03, worse) | **fails the bar set before the tier-2 run** |
| 3. lower the fragment hydrogen floor by one step | first +3/−1, in the 20 +1/−1; isopimpinellin 30 → 2 | first +1/−13, in the 20 +4/−12 | not run | more harm than good |
| 4. drop the ion left by an adduct's neutral loss ([M−H]− of formate, acetate and chloride adducts, [M+H]+ of ammonium ones) and its isotope region, as the precursor's is | 33 molecules affected; one rank moves each way | 12 affected; none moves | not run | no effect: aripiprazole 318 → 27, losartan 7 → 19 |

- **Fix 2 on tier 2** was held to a bar set before the run: gains beat losses at first place with a sign-test
  p < 0.05, and the 20 no worse. It failed.
  - The mechanism is real where a near-empty spectrum sits beside a full one: molecules with a spectrum of at most 3
    peaks beside one of 10 or more go from 56.3 to 57.8 % first (+64/−46, p = 0.10).
  - Elsewhere the weighting hands the decision to the largest spectra, often the noisier ones. MoNA goes from 67.6 to
    63.6 % (+11/−30, p = 0.004) and RIKEN from 28.0 to 32.6 % (+23/−8, p = 0.01).
  - A narrower rule (down-weight only spectra of at most 3 peaks) is untested. Both dev tiers have now been read for
    it, and the held-out slice is the only clean data left.
- **Reading:** on the test-like slice the formula is in the 20 for 96.8 % (182 of 188), so a perfect scorer would win
  back six. What remains in numbers is the GNPS uploads', mostly their upload quality, which the competition's own
  spectra do not seem to share. The scorer is not tuned further for this stage; the populated cut is the one measured
  gain, and it sits outside the scorer.

### Would a molecule that no database lists bring a new formula?

The test's third class is defined as not in PubChem. Two readings (session):

- **The class-3 proxy.** Of the 1,010 GNPS uploads in no database, 1,006 (99.6 %) have a formula that some PubChem or
  COCONUT structure also carries, necessarily another structure: a median 243 of them, 44 at the 10th percentile. For
  895 (88.6 %) that includes a biologically annotated structure. They are one combinatorial chemistry, bile-acid
  conjugates built from known parts, so this reading is generous.
- **PubChem over time.** PubChem numbers structures in the order they first arrive. The newest 10 % of CIDs among the
  list's usable entries (CID ≥ 165,155,821) are 9.0 M structures, 4,529 of them biologically annotated. For those,
  the share whose formula no earlier CID carried:

| mass (Da) | all | biologically annotated |
|---|---:|---:|
| 150-300 | 0.3 % of 2.4 M | 0 of 994 |
| 300-500 | 1.6 % of 4.0 M | 0.2 % of 2,366 |
| 500-700 | 9.4 % of 1.6 M | 2.4 % of 622 |
| 700-900 | 22 % of 648 k | 15 % of 284 |
| 900-1,200 | 42 % of 319 k | 29 % of 218 |

The newest 5 % and 1 % read the same: 5.5 and 6.1 % new formulas overall. Recent arrivals are mostly vendor and
virtual libraries, and biological annotation reaches new CIDs late, so the annotated sample is small.

**Reading: an unlisted molecule below 500 Da is almost always a new isomer of a known formula; above 700 Da a
new formula is common.** If the third class had the test-like slice's mass mix (72, 82, 23, 6 and 5 molecules in the
five bands), about 1.6 % of it would bring a new formula at the annotated rates and 3.8 % at the overall ones. Nothing
measures that mix. Three consequences:

- **The formula is not what stands between the third class and an answer.** The formula stage hands on the right
  formula for 69 % of the proxy (most of the rest are precursors 10-20 ppm off), and that formula almost always has
  known isomers.
- **Those known isomers fill an unlisted molecule's list.** The lookup returns a full list of wrong structures, and
  nothing in it says the answer is absent. Any generation channel competes with them.
- **A generation channel should take the scorer's own top formulas**, not the populated cut's. The new formulas it
  would need sit mostly above 700 Da, where the cut removes them.

### Adding elements later: an extension index (not built)

The ten elements are the formula stage's choice, not the competition's
([per-query formula enumeration](per-query-formula-enumeration.md), decision 3). The test-like slice holds no other
element, but in 188 molecules an element present in 1 % of the test would be missing with probability about 15 %
(legacy: `research_notes/Candidate molecule pool generation/empirical_bounds.md`). If As, Se, Si or B are ever
added, neither stage needs a rebuild:

- **Keep the formula key as it is.** Its 64 bits are taken by the ten elements (`rules.KEY_LAYOUT`,
  `u64-C7H11N7O7P6S6F6Cl6Br4I4-v1`), and a new layout would re-pack every key of every stage. Give a formula with
  extra elements a second key holding their counts instead. It is 0 for every formula there is now, so no existing
  key changes.
- **Build an extension index from the entries the index drops for their elements.** The builder computes the
  competition key, nearly all of its cost, only for entries it keeps. The 2,097,165 entries dropped for an element
  outside the ten (`build/formula_to_isomer/index/record.json`; every such element, not only these four) were never keyed.
  Finding them again is a filing pass without keys, about the 526 s on 28 processes the formula measurement took.
  Keying them is about 5-6 CPU-hours at the build's average rate, against 244 for the list (estimate). File them
  under the extended key in a second, small index that the lookup reads beside the first.
- **It is the same as a merged index.** The index merges entries only within a formula, and a structure with an
  extra element never shares a formula with one without, so no merge would cross the two files.
- **The formula stage extends the same way.** A formula's score depends only on its own fragments and chance term,
  so the existing scores stand. Enumerate and score only the formulas with at least one new atom, then re-rank. As and
  Se add 4-31 % to a window ([formula results](../results/formula/README.md), "Adding elements").
- **What would force a full rebuild:** changing the filing rule in place (`structures.VERSION`), which makes the
  builder refuse its parts, or changing the key layout.
- **Measure before building.** The extra formulas compete for the 20 on every molecule, and nearly all of them are
  never the answer. Read what they cost the test-like slice's formula-in-the-20 first.

## Evidence and provenance

- **Measured for this note** ([pipeline/results/formula_to_isomer](../results/formula_to_isomer/README.md), scripts in its `scripts/`):
  the formula of every known structure; each dev molecule's 20 formulas; reach, the field and the legacy window
  comparison; the isomer-count fit and extrapolation. Tier 1 is read without the final held-out slice
  (`legacy-pipeline/benchmark/frozen/final_slice_t1.txt`); no answer of that slice was read.
- **Measured after the note** (session, 10 November 2026): the populated cut, the scorer's failures and the four
  fixes, and the new-formula readings. The scripts are not in the repository, so these figures cannot be reproduced
  from this checkout. Tier 1 was read without the held-out slice, filtered at read time. One summary statistic of
  `precursor_error_ppm` was printed over the whole `tier1_meta` table, held-out spectra included, and was not used.
- **The top 20 of a sampled molecule.** The scores hold a sample of 10,000 formulas for a molecule with more than
  10,000. For tier 1 below 900 Da (36 molecules) and tier 2 below 700 Da (33) the whole table was scored here and the
  top 20 is exact. For the rest (5 and 198) the answer and every formula with a known structure were scored exactly
  and their ranks scaled from the sample, which is enough for a lookup, since a formula with no known structure
  returns nothing. Checked on the 69 exact molecules, the estimate names 314 formulas with a known structure in the
  top 20 against 294 in truth, 284 shared, and calls the answer's membership the same way for 67. The test-like
  figures rest on 174 scored, 9 exact and 5 estimated molecules.
- **The list of known structures** is the legacy pipeline's table, read as a list. PubChem entries are keyed by
  PubChem's InChIKey block, so counts are of entries, a few of which are tautomers of one structure under the
  competition's key.
- **Legacy records** are cited by path. Those marked *read* or *checked* I opened; the rest were extracted by two
  readers working from the archive, who checked the figures against the JSON records beside each page. The records
  of the generated libraries and of the MARLIN, FRIGID and own-decoder runs are not in this checkout; they are in git
  tags (`archive/lab/c3x-*`), where I read the two decoder pages and a reader read the others.
- **Not re-derived**: the 99.6 % crowding figure and every legacy board estimate (they need the legacy rankers'
  orders); the within-formula AUCs of the simulators (0.78-0.94 is the range of the records, with readings down to
  0.70 in negative mode and on other sets). The recommendation does not rest on them.
- **Literature** figures were collected by a reader from the papers, repositories and the MassSpecGym leaderboard,
  after the legacy notes' own survey; the two that carry the recommendation (FRIGID 9.05 %, MS-GPT 10.22 %) are also
  in the legacy literature audit, which I read.
