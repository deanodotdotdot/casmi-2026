# Track 3, Idea #16: SCARF-timsTOF-HiCE-MS3, Phase 0 (the simulator's ceiling)

**Outcome: STOPPED AT PHASE 0.** The oracle reads below zero on both slices of the stop rule. On the covered
molecules of np_cho in noref it reads **−0.113 [−0.142, −0.084]** (585 molecules). On the covered molecules of
Enveda natural products it reads **−0.171 [−0.224, −0.120]** (164 molecules). The reason: for the timsTOF
natural-product sets, GLACIER v2's simulation of the answer already matches the query better than a typical real
spectrum of the answer from the public libraries.

Every number in the tables of part (b) is an **oracle**. It uses the answer's label on purpose. It is not the result
of any model, and it must never be reported as one.

The audit used 0 compute units and no GPU. It read no CASMI set, built nothing, trained nothing and downloaded nothing.
The script [`phase0_ceiling.py`](phase0_ceiling.py) was committed (`fe4b60eb`) before its full run.

## The hypothesis

Idea #16 is to port the MIT-licensed SCARF forward simulator (ms-pred), train it without NIST data on timsTOF spectra,
the MultiMS2 20/40/60 eV ladders and the MSnLib MS3 trees, and score the top-100 candidates with it. It would replace
or join GLACIER v2 in the simulated-spectrum channel of the shipped stack `wave_d_s4_t1a`.

Phase 0 asks what a perfect simulator could give through the locked stack, before anything is built.

## The stop rule, and when it changed

The rule that decides is the user's ruling of 2 December 2026, which the coordinator relayed while the script was
being written. That was before the script was committed and before any run of it. The idea is stopped only if the
oracle over the covered molecules in noref reads about zero or below on np_cho (its 95% interval includes zero or lies
under it) AND shows no gain on enveda_0_4. "No gain" was read as: the 95% interval on enveda_0_4 includes zero or lies
under it. Otherwise the outcome is PHASE 0 PASSED.

The brief's original rule was: stop if the np_cho reading scaled to full coverage is under +0.020, or if the covered
Enveda reading is not above zero. It is recorded as information only. It would also stop the idea (−0.113 and
−0.171).

A debug run on 25 molecules per dataset (output in `build/` only) ran before the commit. It already read below zero.
Neither the stop rule nor the oracle's definition was changed after it. Two readings were added after it, as
information only: the variant with same-instrument-class references only, and the split by `trained_on`.

## What was measured

All readings use the frozen dev04 cube (`build/dev04_cube/` of the main checkout, folds 0 to 4) and the judge's cube
kernel, against the frozen baseline `wave_d_s4_t1a`. Paired differences of the reciprocal rank (MRR@25) come with
bootstrap 95% intervals (`judge.paired_boot`, 10,000 draws).

- **The oracle.** For each query spectrum that the simulated channel compares, the oracle takes a real reference
  spectrum of the answer. It uses the evaluation's `twins` references: the answer's own reference spectra
  (`hide_noref`) minus the copies of the query acquisition (`hide_twins`).
  - The reference must have the same adduct, and so the same polarity.
  - Rule (i) prefers the query's instrument class, then the nearest collision energy, then the lowest row.
  - The similarity is the channel's own function: 0.5 cosine + 0.5 weighted entropy, as the cube's `g2_hybrid` was
    built (the ICEBERG backfill's own function for the 15 covered molecules whose answer has only an ICEBERG value).
  - Only the ANSWER's value changes. Every other candidate keeps its value.
  - A spectrum without a reference keeps GLACIER v2's own similarity. It was recomputed from fresh CPU simulations with
    the shipped checkpoints, because the cube's dev simulation stores are no longer on this box.
- **Covered molecule.** The answer is in the shortlist, it has a channel value, and at least one of its compared
  spectra has a same-adduct `twins` reference.
- **Variants** (all oracles):
  - `rule_i`: the reading the stop rule reads.
  - `maxsim`: per spectrum, the reference most similar to the query, out of up to 300. It uses the query to choose,
    so it is an upper reading.
  - `answer_and_wrong`: `rule_i`, and every wrong shortlisted candidate with a real reference of its own also gets its
    real-spectrum similarity (9,191 candidates changed).
  - `same_class_refs`: `rule_i`, but a spectrum counts as covered only when the chosen reference has the query's
    instrument class. Information only.
- **The second reading** (the coordinator's addition): the spectral weights refit out of fold, with the method of
  `track3_multispec_setformer`'s `oof_vm`.
  - 5 folds, and the simulated channel's weight share is chosen on a grid (0 to 1, all weights ≥ 0).
  - The other three channels keep their relative weights.
  - The renorm keeps the spectral term's variance at the shipped value. The realized spectral spread stayed within
    1.7% of the shipped one across the grid.
  - 0.0% prior shrinkage. No prior, formula or library weight was refit.
  - The share is chosen per fold by nolib MRR@25 on the natural-product training folds.
  - The refit was read with the oracle channel and with the shipped channel.

## Controls

| Control | Result |
|---|---|
| Identity readback: the cube's own values through the same path | exactly 0 on every slice, both modes, better = worse = 0, every molecule identical; the same through `judge.py cube` |
| `judge.py cube` (command line, `--no-log`) against the in-process kernel | equal on every variant, slice and mode |
| GLACIER v2 value of 2,923 answers recomputed from fresh CPU simulations, against the cube | median difference 7.0e-8, 99th percentile 0.0048, maximum 0.0226; 93.2% within 0.001, 99.7% within 0.01 |
| The same, from the installed shared GLACIER v2 stores (2,909 shortlisted candidates fully held) | 5.8% exact to 1e-9, 96.6% within 0.001, maximum 0.0124 |
| The GLACIER and ICEBERG similarity functions on 600 oracle pairs | maximum difference 3.3e-16 |
| Positive control: a query against its own stored copy ([`control_twin_copy.json`](control_twin_copy.json), added after the run) | median 0.974 (Enveda), 0.998 (TIMS Bench), 0.990 (Public NP), 0.985 (GNPS); 78–86% at 0.95 or more |
| Uncovered molecules changed by the answer-only variants | 0 on every slice |

The recomputation is not bit-exact. The cube's values come from GPU simulations in stores that no longer exist, and
two GLACIER runs differ by small numerical amounts. The stores the cube used are named in
`pipeline/results/glacier_v2/README.md`; they are gone with their worktree.

## (a) The simulated channel today

The channel's own ranking: each molecule's shortlist is ordered by the channel alone. GLACIER v2 is used where it has
a value, else 1.2003 × ICEBERG (as combiner_v2 backfills it). A molecule without the channel, or whose answer is
outside the shortlist, reads 0.

| Slice | Molecules | GLACIER v2 | ICEBERG backfill | Neither | Channel alone, MRR@25 | Channel alone, top 1 | Stack, noref | Stack, nolib |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| np_cho | 717 | 97.9% | 2.1% | 0.0% | 0.454 [0.425, 0.483] | 29.6% | 0.632 | 0.691 |
| np_0_4 | 1,029 | 98.4% | 1.6% | 0.1% | 0.483 [0.459, 0.506] | 32.6% | 0.703 | 0.753 |
| enveda_0_4 | 168 | 100% | 0% | 0% | 0.539 [0.481, 0.596] | 37.5% | 0.835 | 0.896 |
| timsbench | 17 | 100% | 0% | 0% | 0.297 [0.165, 0.452] | 11.8% | 0.912 | 0.941 |

The channel alone, by the query's collision energy (molecules in brackets). Every TIMS Bench energy is unknown.

| Slice | ≤ 25 eV | 25–45 eV | > 45 eV | Unknown | > 45 eV minus the other known buckets |
|---|---:|---:|---:|---:|---|
| np_cho | 0.469 (253) | 0.455 (187) | 0.496 (146) | 0.376 (131) | +0.033 [−0.035, +0.103] |
| np_0_4 | 0.485 (299) | 0.505 (277) | 0.497 (184) | 0.447 (269) | +0.003 [−0.060, +0.065] |
| enveda_0_4 | 1.000 (1) | 0.545 (107) | 0.520 (60) | none | −0.029 [−0.143, +0.086] |

The channel alone, by the answer's neutral mass:

| Slice | ≤ 350 Da | 350–500 Da | > 500 Da | > 500 Da minus the rest |
|---|---:|---:|---:|---|
| np_cho | 0.431 (335) | 0.458 (231) | 0.498 (151) | +0.056 [−0.011, +0.127] |
| np_0_4 | 0.477 (506) | 0.491 (316) | 0.483 (207) | +0.000 [−0.057, +0.058] |
| enveda_0_4 | 0.582 (79) | 0.543 (56) | 0.429 (33) | −0.137 [−0.276, +0.007] |
| timsbench | 0.303 (16) | 0.200 (1) | none | none |

**No collapse.** The rule written before the run: a bucket collapses when it is at least 0.05 under the other known
buckets and its interval lies under zero. No bucket meets it. The closest is Enveda above 500 Da: −0.137, with an
interval that reaches +0.007, on 33 molecules. The stack reads −0.067 [−0.190, +0.047] on the same split.

## (b) The oracle (all tables: ORACLE)

**Coverage (oracle).** Covered molecules, and the kind of channel value the oracle replaced.

| Slice | Molecules | Covered | Share | GLACIER, all spectra | GLACIER, some spectra | ICEBERG | Covered by same-class references |
|---|---:|---:|---:|---:|---:|---:|---:|
| np_cho | 717 | 585 | 81.6% | 474 | 102 | 9 | 400 |
| np_0_4 | 1,029 | 862 | 83.8% | 714 | 138 | 10 | 605 |
| np_chno | 277 | 248 | 89.5% | 216 | 31 | 1 | 184 |
| enveda_0_4 | 168 | 164 | 97.6% | 157 | 7 | 0 | 44 |
| timsbench | 17 | 17 | 100% | 16 | 1 | 0 | 3 |
| dev_pubchem_only | 501 | 331 | 66.1% | 313 | 18 | 0 | 1 |

**The references rule (i) chose (oracle).** The answer's value, cube against oracle, is the mean over covered molecules.

| Dataset | Covered query spectra | Same instrument class | Classes of the chosen references | Median energy distance | Answer's value: cube → rule (i) → maxsim | Rule (i) below the cube |
|---|---:|---:|---|---:|---|---:|
| Enveda natural products | 365 | 20.5% | QTOF 138, Orbitrap 131, timsTOF 75 | 0.0 eV | 0.645 → 0.567 → 0.785 | 56.7% |
| TIMS Bench plant standards | 32 | 18.8% | Orbitrap 23, timsTOF 6, QTOF 3 | 2.9 eV | 0.488 → 0.482 → 0.618 | 41.2% |
| Public natural products | 1,283 | 79.1% | Orbitrap 798, QTOF 360 | 2.9 eV | 0.533 → 0.501 → 0.641 | 52.0% |
| GNPS timsTOF stress | 2,144 | 5.4% | Orbitrap 1,706 (830 from REFRAME), QTOF 296 | 1.7 eV | 0.568 → 0.710 → 0.775 | 16.4% |

**The oracle readings, noref (oracle).** Covered molecules only. B/W is the count of molecules that move up and down.

| Slice | rule (i): decides | maxsim | answer and wrong | same-class references only |
|---|---|---|---|---|
| np_cho | **−0.113 [−0.142, −0.084]** (585; 73/204) | +0.046 [+0.023, +0.068] (127/59) | −0.117 [−0.146, −0.089] | −0.076 [−0.110, −0.042] (400) |
| np_0_4 | −0.102 [−0.125, −0.079] (862) | +0.034 [+0.017, +0.051] | −0.106 [−0.129, −0.084] | −0.069 [−0.094, −0.043] (605) |
| np_chno | −0.096 [−0.130, −0.063] (248) | +0.000 [−0.020, +0.019] | −0.099 [−0.135, −0.066] | −0.065 [−0.105, −0.027] (184) |
| enveda_0_4 | **−0.171 [−0.224, −0.120]** (164; 8/57) | +0.011 [−0.012, +0.034] (12/5) | −0.161 [−0.214, −0.111] | −0.079 [−0.136, −0.029] (44) |
| timsbench | −0.157 [−0.314, −0.039] (17) | +0.029 [+0.000, +0.088] | −0.147 [−0.284, −0.029] | 0.000 (3) |
| dev_pubchem_only | +0.079 [+0.053, +0.106] (331) | +0.084 [+0.060, +0.111] | +0.077 [+0.052, +0.105] | 0.000 (1) |

**The same, nolib (oracle).**

| Slice | rule (i) | maxsim | answer and wrong | same-class references only |
|---|---|---|---|---|
| np_cho | −0.134 [−0.168, −0.101] | +0.085 [+0.058, +0.112] | −0.155 [−0.188, −0.122] | −0.098 [−0.138, −0.057] |
| np_0_4 | −0.120 [−0.147, −0.095] | +0.064 [+0.044, +0.084] | −0.134 [−0.161, −0.109] | −0.087 [−0.117, −0.057] |
| np_chno | −0.110 [−0.148, −0.074] | +0.010 [−0.013, +0.033] | −0.111 [−0.150, −0.074] | −0.077 [−0.121, −0.035] |
| enveda_0_4 | −0.201 [−0.259, −0.144] | +0.037 [+0.005, +0.068] | −0.184 [−0.243, −0.126] | −0.119 [−0.189, −0.057] |
| timsbench | −0.128 [−0.284, +0.020] | +0.059 [+0.000, +0.147] | −0.118 [−0.275, +0.020] | +0.167 (3) |
| dev_pubchem_only | +0.087 [+0.060, +0.116] | +0.094 [+0.068, +0.122] | +0.071 [+0.045, +0.100] | 0.000 (1) |

**Three ways to read rule (i) in noref (oracle).** "Scaled" is the whole-slice reading divided by the covered share.

| Slice | Covered only | Whole slice | Scaled to full coverage |
|---|---|---|---:|
| np_cho | −0.113 [−0.142, −0.084] | −0.092 [−0.117, −0.068] | −0.113 |
| np_0_4 | −0.102 [−0.125, −0.079] | −0.085 [−0.105, −0.067] | −0.102 |
| np_chno | −0.096 [−0.130, −0.063] | −0.086 [−0.117, −0.056] | −0.096 |
| enveda_0_4 | −0.171 [−0.224, −0.120] | −0.167 [−0.218, −0.117] | −0.171 |
| timsbench | −0.157 [−0.314, −0.039] | −0.157 [−0.314, −0.039] | −0.157 |
| dev_pubchem_only | +0.079 [+0.053, +0.106] | +0.052 [+0.034, +0.070] | +0.079 |

The answer-only variants change no uncovered molecule, so the scaled reading equals the covered reading. The scaling
assumes that the uncovered molecules would move as the covered ones do. That may be wrong: an uncovered answer has no
public spectrum of its adduct, so it is often a rarer or PubChem-only compound (dev_pubchem_only is 66% covered against
82–100% elsewhere).

For the maxsim variant, whole slice in noref: np_cho +0.037 [+0.018, +0.056], enveda_0_4 +0.011 [−0.012, +0.033].

**The weights refit out of fold (oracle).**

| Channel the refit used | Share chosen per fold (0–4) | np_cho, noref, covered | enveda_0_4, noref, covered | np_cho, nolib, covered |
|---|---|---|---|---|
| shipped GLACIER v2 | 0.374 (the shipped share) in 5 of 5 | 0.000 (identical to the baseline) | 0.000 | 0.000 |
| rule (i) oracle | 0.0 in 5 of 5 | −0.041 [−0.059, −0.023] | −0.041 [−0.074, −0.010] | −0.048 [−0.067, −0.028] |

The oracle refit against the shipped refit is the same as the second row, because the shipped refit equals the
baseline. On the natural-product training folds, the rule-(i) oracle channel ranks worse than no simulated channel. So
the refit gives it no weight, and the reading is the cost of dropping the channel.

**Who could have memorized the answer.** GLACIER v2's training tables excluded only the development answers with
`trained_on` false. Every molecule of the dev04 cube has `trained_on` false (866 of the 3,332 Public NP molecules,
2,336 of the 8,033 GNPS molecules). So GLACIER v2 never trained on any answer of this audit, and a memorized answer
does not explain its high value. The `trained_on` split in the record is therefore empty on the trained side.

## What the result means

- **A simulator as good as a typical real spectrum of the answer would lose ranks.** On the timsTOF natural-product
  sets, real references of the answer are less similar to the query than GLACIER v2's simulation: 0.567 against 0.645
  on Enveda. Most of those references were measured on another instrument class: 80% on Enveda, 81% on TIMS Bench.
  GLACIER v2's simulation is conditioned on timsTOF.
- **Same-instrument references do not change this.** Where the chosen reference has the query's instrument class, the
  oracle still reads −0.076 on np_cho and −0.079 on Enveda (44 molecules).
- **Only a simulator as good as the best of many real spectra gains.** The maxsim oracle chooses, with the query in
  hand, the best of up to 300 references per spectrum. It reads +0.046 on np_cho, nothing on np_chno, and +0.011 on
  Enveda with an interval that includes zero (noref, covered). This is the most a better simulated channel could give
  through the locked stack, under this oracle.
- **Improving the wrong candidates too costs a little more.** Giving the wrong candidates their real spectra moves
  rule (i) from −0.113 to −0.117 on np_cho. A better simulator also makes wrong isomers look more like the query.
- **GNPS timsTOF stress is the exception.** There the real references (mostly REFRAME Orbitrap spectra of synthetic
  drug-like compounds) beat GLACIER v2 (0.710 against 0.568), and dev_pubchem_only gains +0.079. The board follows
  Enveda natural products, not this set.

**For other ideas that improve only the simulated channel** (a better GLACIER, FIORA, MS3-trained or energy-corrected
simulators, simulated-spectrum translators):

- Their ceiling through the locked stack is about +0.04 to +0.05 on covered np_cho in noref, 0 on np_chno, and not
  significant on Enveda in noref. That is the maxsim reading, and it needs a simulator as good as the best real spectrum.
- Before such an idea is built, it should show on folds 0 to 4 that its similarity for the answer beats GLACIER v2's on
  Enveda and TIMS Bench. A plain real-spectrum match does not.
- The channel alone shows no collapse above 45 eV or above 500 Da, so an energy or mass blind spot is not where its
  headroom is.

## (c) The inputs on this box

Counts after the bans: the method of the prepool sibling's part E, `build_banned_key_set` with every answer key of
the four development datasets (all folds, both keys), the frozen exclusion lists and the identity registry. That is
16,544 banned keys. The cover check of the holdouts found 0 missing. Nothing was downloaded, and no CASMI spectrum was
read.

| Source in `build/clean/combined.parquet` | Spectra | Molecules | CHO molecules | Energies | Notes |
|---|---:|---:|---:|---|---|
| Real timsTOF after the bans | 1,137,307 | 182,939 | **7** (30 spectra) | ≤ 25: 215,039; 25–45: 323,817; > 45: 298,715; stepped: 299,736 | all `enveda-180` (1,137,312 before the bans); the other timsTOF rows (`gnps` 22,763, `enveda-np-examples` 1,182, TIMS Bench 136, MS-DIAL 1) are all banned; top adducts [M+H]+ 587,762, [M-H]- 182,308, [2M+Na]+ 175,691; precursor > 500: 318,152 |
| MultiMS2 (`multims2`), before the bans | 24,546 | | | | all QTOF |
| MultiMS2 after the bans | 14,081 | 1,593 | 88 | ≤ 25: 3,534; 25–45: 5,188; > 45: 5,359 | [M+H]+ 8,702, [M-H]- 4,333 |
| MSnLib MS2 (`pluskal_ms2`) after the bans | 385,421 | 41,902 | 2,345 | ≤ 25: 137,645; 25–45: 76,557; > 45: 28,085; stepped: 143,134 | Orbitrap |
| MSnLib MS3 trees (`*_msn.mgf`) | none on this box | | | | only FIORA's MSnLib loader scripts match the name, under `build/fiora/downloads/fiora_repo/` |
| SCARF code | not on this box | | | | `ms_pred` cannot be imported; no Python file of the repository names SCARF |

The timsTOF training data hold 7 CHO molecules. np_cho is the slice the idea targets.

What [other_data.md](../../../other_data.md) says (quoted; nothing was fetched):

- MSnLib MS3: "| MSnLib MSn trees (MS3+) | [Zenodo 21105617](https://zenodo.org/records/21105617) `*_msn.mgf`
  (about 6.8 GB) | deeper fragmentation of train's MSnLib molecules | 0 | Low (auxiliary fragment tasks only) |". The
  file names no licence for this record. Its MS2 convenience copy, Zenodo 23494858, is "CC BY". The host's ruling for
  "CC BY-SA, 'other' or unspecified licences" is "Should be fine".
- MultiMS2: "43,728 validated spectra of 2,899 compounds"; GitHub `zamboni-lab/MultiMS2` (77 MB mgf); Zenodo 17417089
  (MIT, processing workflow), 17250693 and MSV000099369 (CC0).
- ms-pred (ICEBERG, GLACIER, MARASON, SCARF): "https://github.com/coleygroup/ms-pred (MIT)". "MassSpecGym-trained
  weights are free and host-approved; NIST weights are ineligible." "Training needs about 2 × 24 GB GPUs."

No build plan is given. The coordinator asked for one only if Phase 0 passes.

## Places where a document disagrees with the box

1. **MultiMS2.** other_data.md says 43,728 spectra. The cleaned table holds 24,546 `multims2` rows, all QTOF, and
   14,081 after the bans.
2. **MSnLib MS3 licence.** other_data.md names no licence for Zenodo 21105617.
3. **The judge's hook.** The brief said a `--hook` could replace the channel's values before combination. In
   `judge.py`, the hook receives the combined total after combination. The audit registered each variant as a
   channel on a writable copy of the cube (in this worktree's `build/`) and used `--override glacier_col=...` and
   `iceberg_col=...`.
4. **GNPS energies.** The cube built GLACIER v2's values for GNPS timsTOF stress with a 35 eV fallback and no energy
   matching (`pipeline/results/forensic_0cu/scripts/build_dev_features.py`). The shipped profile `wave_d_s4_t1a` uses
   energy matching with the 20/40/60 eV merge. The audit followed the cube.
5. **GLACIER v2's dev stores.** `pipeline/results/glacier_v2/README.md` names dev stores in a worktree that is no
   longer on this box. The installed shared stores hold every needed simulation for only 2,909 shortlisted dev
   candidates.
6. **The oracle's direction.** The brief expected the oracle to flatter the idea. It does in one way (only the answer
   improves). But on the timsTOF sets it also understates a perfect timsTOF simulator, because most real references
   come from other instruments. The maxsim and same-class readings bound both effects.

## Proposed graveyard line (for the integrator)

```json
{"id": "scarf-simulator-ceiling-02dec", "date": "2026-12-02", "track": "track3", "idea": "SCARF-timsTOF-HiCE-MS3 (Deep Research Idea #16): port the MIT ms-pred SCARF simulator, train it NIST-free on timsTOF spectra, MultiMS2 ladders and MSnLib MS3 trees, and score the top-100 candidates with it in the simulated-spectrum channel", "verdict": "DEAD", "evidence": "Phase 0 oracle on dev04 folds 0-4 (0 CU, no CASMI read): the answer's simulated-channel value replaced by its similarity to a real twins reference of the answer (same adduct, same instrument class first, nearest energy); covered molecules, noref, vs wave_d_s4_t1a: np_cho -0.113 [-0.142, -0.084] (585, 82% covered), enveda_0_4 -0.171 [-0.224, -0.120] (164); same-class references only np_cho -0.076, enveda -0.079; best of up to 300 references chosen with the query np_cho +0.046 [+0.023, +0.068], np_chno 0.000, enveda +0.011 [-0.012, +0.034]; out-of-fold refit of the channel's share (w >= 0, variance locked) gives the oracle channel share 0 in 5/5 folds; no collapse of the channel above 45 eV or 500 Da; the timsTOF training data hold 7 CHO molecules", "why_failed": "GLACIER v2's timsTOF simulation of the answer already matches the query better than a typical real spectrum of the answer from the public libraries (Enveda 0.645 vs 0.567; 80% of those references are from another instrument class), so a simulator as good as a real reference has no headroom on the timsTOF natural-product sets; only one as good as the best of many real spectra gains, about +0.05 on np_cho and nothing significant on Enveda in noref", "rule": "Before building a simulator-only change, show on folds 0-4 that its similarity for the answer beats GLACIER v2's on Enveda and TIMS Bench; the ceiling of a simulator as good as the best real reference is about +0.05 on covered np_cho in noref, 0 on np_chno and not significant on Enveda", "ref": "pipeline/results/track3_scarf_sim/README.md"}
```

## Files

| File | What it is |
|---|---|
| [`phase0_ceiling.py`](phase0_ceiling.py) | the audit (committed before its full run, `fe4b60eb`) |
| [`phase0_ceiling.json`](phase0_ceiling.json) | the record: parts (a), (b) and (c), the controls, the refit, the stop rule |
| [`phase0_oracle_per_molecule.parquet`](phase0_oracle_per_molecule.parquet) | per molecule: coverage, the answer's value (cube, fresh CPU, each oracle), places in every variant and mode |
| `judge_<variant>.json` | `judge.py cube --no-log` records of each variant's whole-slice reading (oracle) |
| [`control_twin_copy.py`](control_twin_copy.py), [`control_twin_copy.json`](control_twin_copy.json) | the positive control, added after the run |
| [`summary.json`](summary.json) | the registry summary |

To run it again: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_scarf_sim/phase0_ceiling.py
--processes 4` (about 2.5 minutes on 4 processes). Its work files (the cube copy, the refit's combiner files) go to
the worktree's `build/track3_scarf_sim/`; nothing outside git is needed to read the record.
