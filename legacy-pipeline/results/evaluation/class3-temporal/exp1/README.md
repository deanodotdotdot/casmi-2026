# c3-temporal, experiment 1: the as-of-T class-3 panel

Assignment `c3-temporal` (branch `lab/c3-temporal`, base `3f3b285`). Code: `benchmark/class3_temporal/`. Tests:
`tests/test_class3_temporal.py`. Inputs are read from the primary checkout (`MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`).

## Pre-registered rule

Committed before the panel was built and before any diagnostic or method reading. The machine-readable copy is
`rule.json`, and the code that applies it is `benchmark/class3_temporal/panel.py` and `views.py`.

**The time proxy** (`cid_dates.json`, from `cid_dates.py`; 130 polite PUG REST requests). 40 CIDs from 1 to 179.2M,
denser above 140M, have creation dates that never decrease with the CID (Kendall tau 0.991; the shortfall from 1 is
tied dates of bulk depositions, such as 140.0M to 144.9M on 6 and 7 December 2019). Each cutoff was found by bisection
to within 2,000 CIDs, with 8 live CIDs around it, all on the expected side. CID order therefore defines T.

| date | last CID created before it | first CID found on or after it |
|---|---|---|
| 2023-07-01 | 168,353,645 | 168,355,240 |
| **2024-01-01** | **169,489,322** | 169,490,917 |
| 2024-07-01 | 171,664,972 | 171,666,567 |
| 2025-01-01 | 172,637,954 | 172,639,549 |

The pool's largest CID, 179,257,103, was created on 2026-10-25.

**T.** The cutoff is 2024-01-01, and T = 169,489,322: a molecule is post-T when its deposition CID is above T. If fewer
than 300 molecules are eligible, T moves to 2023-07-01 and nothing else changes. The sizes at 2023-07-01, 2024-07-01
and 2025-01-01 are reported as information.

**Deposition CID.** It is the smaller of two CIDs: the pool row's CID, and PubChem's smallest CID with the same
connectivity (PUG REST `fastidentity`, `identity_type=same_connectivity`, which ignores stereochemistry and isotopes).
The pool's CID alone is not enough. It is the InChIKey block's most-cited CID (`pool/build.py`), so a documented
molecule may have an earlier, uncited stereoisomer or flat record.

**Query molecules.** A molecule enters the panel when all of these hold:
- it is a library metric key (a pool `in_library` row) that is not in COCONUT;
- its exact mass is 157 to 1,159 Da;
- it has at least one cleaned spectrum with one of the ten test adducts;
- its deposition CID is above T;
- no metric-key alias of it in the pool was created at or before T or is in COCONUT. An alias is a pool row with the
  same metric key and heavy-atom composition under another key (`benchmark/aliases.py`'s rule, found here through an
  RDKit ElementGraph prefilter);
- it is not in tier 1's final slice. Only membership is checked, through `rankers.realistic.final_mask`; the slice's
  molecules are never read.

**Query spectra.** At most 16 per molecule, all with test adducts. timsTOF spectra come first. Within each instrument
group the spectra are taken round robin over the adducts, in the order of `clean.adducts.TEST_ADDUCTS`.

**Strata.**

| stratum | definition |
|---|---|
| NP-like | NP-likeness above 0 (`predict.scorers.poolprior.structure_features`) |
| timsTOF | at least one timsTOF query spectrum |
| documented | `pmid_count` above 0 |
| source | the library of most of its query spectra |
| multiplex | its metric key or InChIKey block is among the `data/gnps_multiplex` structures |
| enveda-180 | it has a spectrum in enveda-180 |
| tier 1, tier 2 | membership of the benchmark tiers |

**The headline stratum is NP-like, not multiplex and not enveda-180.**

**Exposure flags.** Each molecule records five flags:
- whether it is in `exclude_keys.txt`;
- whether it is in `exclude_alias_keys.txt`;
- whether it could have been a ranker training positive (any library molecule outside `exclude_keys.txt`);
- whether it has a competition `train.parquet` spectrum;
- MassSpecGym membership, left null because its labels are not on this machine.

**Views.**
- **asof.** The library hides every spectrum of the panel and of every library molecule whose deposition CID is above
  T. These are the siblings, and COCONUT molecules among them are hidden too. The pool hides every row with a CID
  above T that is not in COCONUT, plus the answers and their aliases.
- **exact.** The library hides the panel's spectra only. The pool hides the answers and their aliases.
- **Molecules in no database.** Library molecules with CID -1 that are not in COCONUT stay visible in both views,
  because their deposition date is unknown. Hiding them would also hide old library-only molecules from MassBank,
  RIKEN and MoNA.

**The split.** Molecules go 70/30 to dev and confirmation, seed 0, blocked by generic Murcko scaffold. An acyclic
molecule is its own group. Only the dev part is read in this session; the confirmation part is never read.

**The characterisation (exposure-free).**
- The shared novelty diagnostics (`nn_lib`, `nn_poolA`, `scaffold_seen`) on the dev part, overall and by stratum,
  under both views.
- Tier 1's dev groups under tier 1's standard class-3 condition, as the reference.
- The composition of the panel.
- The generator's reach with perfect retrieval (`rankers/class3/oracle.py`'s rule) under both views. This reach is a
  ceiling, not a reading.

**The expectation, stated before.** Under asof, the dev part's `nn_lib` and its oracle reach should be lower than under
exact, and closer to tier 1's would-be 3 than to would-be A. The sibling hiding does not matter for this panel if the
two views differ by less than 0.02 in median `nn_lib` and by less than 2 points in reach.

### Amendment, before the build (6 November 2026, 00:22)

The rule named PubChem's `fastidentity` structure search for the same-connectivity CIDs. After 100 of the 1,548
candidates it stalled on timeouts and retries. The lookup was switched to PubChem's precomputed relation of the pool
CID (`compound/cid/<cid>/cids/JSON?cids_type=same_connectivity`), which has the same definition, and re-run for every
candidate.

On the first 100 candidates the two lookups returned the same minimum CID for all 100
(`build/class3_temporal/connectivity_smiles_first100.json` against `connectivity.json`). Nothing else changed, and no
panel had been built.

### Amendment, before any diagnostic (6 November 2026, 00:28): a third view, loo

A dry run of the build, written to a scratch directory and discarded, used the lookups fetched so far. It showed that
the panel at T is nearly the whole post-T library cohort: about 1,300 molecules against 164 other post-T library
molecules (siblings).

The brief's "exact" view hides every panel molecule at once, so it already hides most same-era siblings. Asof and exact
can therefore differ only by those 164 molecules and by the pool. They cannot show what the hypothesis is about:
whether hiding same-era siblings matters, compared with an exact-identity condition that leaves them visible.

A third view is therefore added and reported beside the other two, as information:
- **loo** is the exact-identity condition one molecule at a time. Only the molecule's own spectra, its pool row and its
  aliases are hidden, and every other panel molecule stays visible.

Each reader leaves out each molecule's own keys (its metric key and aliases) under every view. Under asof and exact
those keys are hidden anyway. Nothing else in the rule changed, and no diagnostic had been computed.

## Results

### The panel (`panel.json`, sha256 `7b027002b8898d521049f05f976b3a8917e233a83457ba82095bc1fa45cc7837` in `panel_manifest.json`)

**Size.** At T = 169,489,322 (2024-01-01) the panel has **1,294 molecules: 906 dev and 388 confirmation**, in 846
scaffold groups. The largest group is the generic cyclohexane scaffold, with 110 molecules. More than 300 molecules are
eligible, so the fallback cutoff was not used.

| cutoff | T | eligible |
|---|---|---|
| 2023-07-01 | 168,353,645 | 1,517 |
| **2024-01-01** | **169,489,322** | **1,294** |
| 2024-07-01 | 171,664,972 | 444 |
| 2025-01-01 | 172,637,954 | 275 |

The sizes come from `panel.json`, `sizes_by_cutoff`.

**Exclusions** at 2024-01-01, among the 1,548 candidates (`stages.json`):
- 225 have a pool CID at or before T;
- 20 are in tier 1's final slice (membership only);
- 5 have an earlier same-connectivity CID;
- 4 have an alias created before T.

The 5 with an earlier CID are exactly the case the deposition-CID rule was written for. All 5 are documented
(`pmid_count` 1): the pool's most-cited CID is recent, but the same connectivity was in PubChem much earlier, for
example CID 10,010,658 against 171,663,350. All 1,548 lookups answered, and every relation contains the pool's own CID.

**Aliases.** The alias routine recovers all 98 frozen aliases of 60 tier-1 dev molecules, with no extra. That is a
check against `benchmark/frozen/alias_keys_t1.json`, after the ElementGraph hash was fixed to ignore stereochemistry.
On the panel, only 4 of the 1,548 candidates have an alias, all PubChem rows created long before T. Tier 1 has aliases
for 7 % of its molecules; recent single-depositor CIDs rarely have tautomer duplicates.

**Siblings.** Only **164 library molecules** are siblings: post-T but outside the panel. The panel is nearly the whole
post-T library cohort.

**Strata** (whole panel / dev part):

| stratum | panel | dev |
|---|---|---|
| NP-like | 1,084 | 764 |
| headline (NP-like, not multiplex, not enveda-180) | **1,040** | **733** |
| timsTOF | 76 | 49 |
| documented | 6 | 4 |
| multiplex | 60 | 42 |
| enveda-180 | 8 | 3 |
| tier 1 | 38 | 25 |
| tier 2 | 0 | 0 |

**Exposure.**
- 1,256 molecules (all but the 38 tier-1 molecules) could have been ranker training positives.
- 1,281 have a spectrum in the competition's `train.parquet`.
- MassSpecGym membership is not determined, because its labels are not on this machine.

### Composition of the dev part (`novelty.json`, `composition`)

- **Mass.** Median 443 Da, 10th to 90th percentile 315 to 574 Da, 156 molecules below 348 Da. Tier 1's median is
  432 Da.
- **Query spectra.** 1,856 in all, **1 per molecule at the median**.
- **Adducts.** [M+H]+ 1,193, [M-H]- 273, [M+Na]+ 237, [M+K]+ 71, the rest 82.
- **Instruments.** QTOF 857, Orbitrap 713, unknown 153 and **timsTOF only 133**. Only 49 dev molecules have a timsTOF
  query spectrum; tier 1 is all timsTOF.
- **Source.** gnps 682, spectraverse 125, massbank 65, pluskal_ms2 16, others 18.

### The shared novelty diagnostics (`novelty.json`; per molecule `novelty_panel.csv`)

| group / view | n | `nn_lib` median | `nn_lib` >= 0.85 | `nn_poolA` median | scaffold seen (of ring systems) | acyclic |
|---|---|---|---|---|---|---|
| panel dev, asof | 906 | **0.923** | 55.5 % | 0.925 | 88.2 % | 355 |
| panel dev, exact | 906 | 0.923 | 55.9 % | 0.926 | 88.2 % | 355 |
| panel dev, loo | 906 | 0.973 | 61.7 % | 0.973 | 92.0 % | 355 |
| panel dev headline, asof | 733 | **0.943** | 58.7 % | 0.944 | 87.1 % | 313 |
| panel dev headline, loo | 733 | 1.000 | 66.0 % | 1.000 | 91.4 % | 313 |
| panel dev timsTOF, asof | 49 | 0.667 | 12.2 % | 0.685 | 85.4 % | 1 |
| panel dev tier 1, asof | 25 | 0.587 | 4.0 % | 0.656 | 92.0 % | 0 |
| tier-1 dev would-be A, t1c3 | 894 | 0.645 | 10.2 % | 0.784 | 80.9 % | 41 |
| tier-1 dev would-be B, t1c3 | 242 | 0.633 | 7.0 % | 0.688 | 77.8 % | 8 |
| tier-1 dev would-be 3, t1c3 | 1,010 | **0.619** | 2.5 % | 0.669 | 74.7 % | 58 |
| NP panel (148 dev members), t1c3 | 148 | 0.785 | 25.7 % | 0.857 | 89.4 % | 6 |

The full bins, [0, 0.3) to [0.85, 1.0], are in `novelty.json` for every group and stratum.

### The generator's reach with perfect retrieval (`oracle.json`; per molecule `oracle_dev.csv`)

| view | dev (906) | headline (733) | not multiplex (864) | timsTOF (49) | tier 1 (25) |
|---|---|---|---|---|---|
| asof | **58.1 %** (526) | 58.7 % (430) | 56.7 % | 26.5 % | 24.0 % |
| exact | 58.1 % (526) | 58.7 % (430) | 56.7 % | 26.5 % | 24.0 % |
| loo | 74.3 % (673) | 77.6 % (569) | 73.6 % | 26.5 % | 24.0 % |

The same oracle reaches 4.4 % of tier 1's would-be 3, 40.5 % of would-be A and 15.7 % of would-be B
(`results/rankers/class3/oracle_t1.json`). Under asof, 415 of the 526 reached molecules are reached by a single edit.

### What the panel is (`describe.json`; post hoc, information only)

This section was added after `novelty.json` was read and is not part of the pre-registered rule.

**Families.** The dev part is mainly **synthetic fatty-acyl conjugate series** (by the class-3 pool probe's SMARTS
families):
- 205 N-acyl amino acids with a fatty acyl;
- 165 fatty-acid esters (FAHFA-like);
- 162 other esters;
- 97 N-acyl amines;
- 216 "other" and 24 other acyclic structures.

Tier 1's would-be 3 is another conjugate population: 665 of its 1,010 molecules are steroid esters. Would-be A is
mostly "other" (468 of 894). Most of the fatty-acyl series are not in the `data/gnps_multiplex` FILTERED partitions, so
they are not flagged multiplex and fall in the headline stratum.

**Nearest neighbours.** Under asof, the dev molecules' nearest visible library structures are:
- in PubChem at or before T for 481;
- in no database for 268;
- in COCONUT for 157.

Among the 503 with `nn_lib` at least 0.85, those counts are 294, 186 and 23. The neighbours are chain homologues: the
radius-2 Morgan fingerprint does not see a CH2 more or less in a fatty chain. With every no-database library molecule
hidden as well (15,816 molecules), the median `nn_lib` is still 0.829 (headline 0.837).

**The ring-containing headline molecules (420).** Their median `nn_lib` is 0.740 under asof, 0.747 under exact and
0.820 under loo. Scaffolds are seen for 87.1 % under asof.

## What it says

1. **Time.** CID order is a monotone proxy for PubChem deposition (`cid_dates.json`), and T = 2024-01-01 gives
   1,294 molecules. Fetching CID-Date.gz is not needed to define T.
2. **The neighbourhood is not test-like.** The pre-stated expectation was that the as-of-T neighbourhood would be
   closer to tier 1's would-be 3 than to would-be A. It is not. Under asof the dev part's median `nn_lib` is 0.923 and
   its perfect-retrieval reach 58.1 %, against 0.619 and 4.4 % for would-be 3 and 0.645 and 40.5 % for would-be A. The
   post-2024 library cohort is dominated by GNPS uploads of synthetic lipid-conjugate series, whose homologues were in
   PubChem or the library before T. The hidden test's class 3 (natural-product-like molecules measured by Enveda) is
   unlikely to look like that.
3. **Sibling hiding beyond the panel does not matter; hiding the panel's own cohort does.** Asof and exact differ by
   less than 0.02 in median `nn_lib` (0.923 against 0.923) and by less than 2 points in reach (58.1 % both). By the
   rule stated before, the extra sibling hiding therefore does not matter for this panel. The reason is structural: the
   panel is nearly the whole post-T cohort (164 siblings), so "exact" already hides it. Against loo, the
   exact-identity condition one molecule at a time, the as-of-T view removes 0.05 of median `nn_lib` and 16 points of
   reach (74.3 % to 58.1 %). Hiding a same-era cohort at once is what the time split adds.
4. **The test-like part is small.** Of 906 dev molecules, only 49 have a timsTOF query and 25 are tier-1 molecules
   (excluded from ranker training). Both small groups read like tier 1's would-be groups: median `nn_lib` 0.59 to
   0.67 (would-be 3 0.62, would-be A 0.65), and reach about 25 %, between would-be B's 15.7 % and would-be A's
   40.5 %.

## Limits

- **Exposure.** The panel's molecules outside tier 1 (1,256 of 1,294) were not held out of the contrastive ranker's
  training. The diagnostics above are exposure-free, but experiment 2's channel MRR is not.
- **Spectra.** Most query spectra are QTOF or Orbitrap (one spectrum per molecule at the median), not timsTOF.
- **The fingerprint.** The radius-2 Morgan fingerprint calls chain homologues identical, so `nn_lib` of 1.0 is
  partly that artefact. It is the shared diagnostic, used for all three tracks.
- **Molecules in no database** stay visible by the rule. Hiding them too lowers the median `nn_lib` only to 0.83.
- **The siblings' CIDs** are the pool's CIDs. Only the 1,548 candidates' CIDs were corrected by the lookup, and the
  pool's PubChem rows (other than library rows) keep their most-cited CID.
