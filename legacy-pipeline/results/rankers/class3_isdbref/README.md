# c3-isdbref: ISDB simulated spectra as extra analogue references for the class-3 channel (6 November 2026)

Assignment `c3-isdbref` (branch `lab/c3-isdbref`, base `c0e712d`), CPU only. The rule was committed before any table,
fit or reading existed ([PREREGISTRATION.md](PREREGISTRATION.md), commit `ed5e4d2`). Code: `rankers/class3_isdbref/`;
tests: `tests/test_class3_isdbref.py`; private outputs: `build/isdbref/`.

## In short

- **The candidate.** Arm 1 adds the best 10 ISDB structures (CFM-ID 4 energy-summed spectra of LOTUS natural products)
  that are not already among a molecule's measured analogues as extra relatives of the channel. Their similarities feed
  the channel's own features, and one flag marks ISDB-only candidates. The channel is refitted on tier 2 by its own
  procedure. Arm 0 is the channel refitted on measured relatives only.
- **The reproduction checks pass.** Under the registered model, arm 0's tier-1 dev tables reproduce the radius tool
  molecule for molecule at exact and r0.7. Arm 0's refit reads 0.0451 and 0.0249 against the radius tool's 0.0446 and
  0.0248, with reach identical, which is within the stated tolerances ([repro_check.json](repro_check.json)).
- **The pre-registered bar is met** ([readings.json](readings.json), `bar`). Arm 1 minus arm 0 class-3 MRR over the dev
  set (2,146 molecules):
  - **exact: +0.0023 [+0.0005, +0.0043]** (0.0451 to 0.0473);
  - **r0.7: +0.0022 [+0.0009, +0.0037]** (0.0249 to 0.0271).
  
  Real reach rises from 235 to 250 molecules at exact and from 152 to 167 at r0.7, with none lost.
- **The mechanism is the one hypothesised.** Every newly reached molecule is reached only through ISDB relatives, and
  their answer-making relatives are mostly structures without a measured spectrum. These molecules carry the whole gain:
  +0.0025 of the +0.0023 at exact and +0.0018 of the +0.0022 at r0.7 ([gained.json](gained.json)). Oracle reach rises
  from 444 to 506 (exact) and from 345 to 416 (r0.7).
- **The gain is small and confined to would-be A** (natural products, LOTUS by construction): +0.0058 [+0.0011, +0.0105]
  at exact and +0.0053 [+0.0019, +0.0089] at r0.7. Would-be B and would-be 3 (the class-3 proxy) gain no reach. Their MRR
  differences are -0.0008 and -0.0001 at exact, 0 and 0 at r0.7.
- **It costs slots.** Arm 1 takes candidates for about 2 points more molecules in every group under class 3, and under the
  class-1 mask for 28.4 % of dev molecules against 26.4 %: **+2.05 points [+0.89, +3.31]** ([class1.json](class1.json)).
- **Recommendation**: keep the tooling and the record; do not change the served channel on this evidence alone; no GPU
  follow-up is justified (see "Recommendation").

## The ISDB references (`references.py`; [jobs/parse.json](jobs/parse.json), [jobs/keys.json](jobs/keys.json), [jobs/build.json](jobs/build.json), [references.json](references.json))

- **Parsing.** Both energySum MGFs were parsed with `clean.readers.iter_mgf` (through
  `rankers.isdb.build_index.iter_records`): 149,176 positive (`[M+H]+`) and 148,908 negative (`[M-H]-`) records, none
  without a SMILES.
- **Keying.** The 150,455 distinct (SMILES, InChI) pairs were all keyed from the SMILES
  (`benchmark.scorer.key_and_composition`), giving 148,935 distinct metric keys. The metric key differs from the
  record's own InChIKey first block for 16,342 positive and 16,260 negative kept records.
- **Cleaning, and only this.**
  - Dropped: no point was non-finite or non-positive; 34 positive and 106 negative one-peak records (CFM-ID's failure,
    the precursor alone).
  - Duplicates: one record per (metric key, polarity) was kept, the smallest InChIKey; 1,402 and 1,408 keys had several
    records.
  - Scale: intensities were divided by the base peak.
  - Kept as CFM-ID wrote them: no floor, cap or merge. 19,690 and 18,581 kept peak pairs sit within 20 ppm of each other
    and stay separate. The analogue search's own preprocessing (the cut below the precursor m/z minus 17 Da, sqrt and
    entropy weights) applies as it does to library rows.
- **The result.** 294,946 spectra (22.5 M positive and 16.8 M negative peaks; median 145 and 103 peaks a spectrum) over
  **148,891 structures**, of which 146,055 have both polarities. These counts are identical to the earlier ISDB index
  (`results/rankers/isdb/README.md`).
- **Overlap with the library.** 11,525 of the ISDB structures are library molecules with a measured spectrum.
  **137,366 are not.** 148,713 sit on a tier-A pool row.
- **Coverage of tier-1 dev's neighbourhoods.** These counts use the ISDB structures visible under class 3:

  | group | n | answer has an ISDB spectrum (hidden) | visible ISDB structure at Tanimoto >= 0.7 | >= 0.5 | >= 0.3 |
  |---|---|---|---|---|---|
  | all | 2,146 | 309 | 454 | 1,412 | 2,068 |
  | would-be A | 894 | 308 | 313 | 531 | 844 |
  | would-be B | 242 | 1 | 30 | 89 | 218 |
  | would-be 3 | 1,010 | 0 | 111 | 792 | 1,006 |

## Hiding (`hiding.py`; tests; the search audits in [jobs/](jobs/))

- **Class 3, tier t.** The hidden set is the tier's molecule keys and alias keys
  (`benchmark.conditions.hidden_candidate_keys`) plus the InChIKey first blocks of its answers: 3,139 keys for tier 1,
  against the standard 2,928. An ISDB row is hidden when its metric key or its own InChIKey block is in the set, and the
  hiding is widened to every row of that structure. That hides 806 rows (441 structures) for tier 1 and 2,768 rows (1,439
  structures) for tier 2 ([references.json](references.json)). Tier 2's fit used tier 2's set.
- **r0.7.** Per molecule, every ISDB structure at Morgan r2/2048 Tanimoto >= 0.7 to the answer is also hidden. The ISDB
  search runs under each molecule's own mask, so no post-filter is involved.
- **Class 1** (the cost proxy) hides nothing, since ISDB holds no query spectrum.
- **Audits.** Every ISDB list was checked against its molecule's hidden keys, its InChIKey blocks, the answer's own key
  and (at r0.7) the radius. There were **0 violations** in tier 2 (1,439 answers with an ISDB spectrum), tier-1 exact and
  tier-1 r0.7 (309 dev answers with one): [jobs/isdb_t2_class3.json](jobs/isdb_t2_class3.json),
  [jobs/isdb_t1_class3.json](jobs/isdb_t1_class3.json), [jobs/isdb_t1_r0.7.json](jobs/isdb_t1_r0.7.json).
- **Tests.** `test_answer_own_isdb_spectrum_never_reaches_its_relatives` shows that the leak is real: without hiding, the
  answer's own ISDB spectrum is its best analogue. It also shows that the class-3 hiding removes that spectrum and a
  tautomer record sharing its InChIKey block, and that r0.7 removes a close analogue too, so no relative ever comes from
  them.

## Method

- **Searches.** The ISDB search uses `predict.scorers.analogue`'s own kernels and constants on the references, each query
  spectrum against its own polarity (negative queries search the negative file), and keeps the best 200 structures. It
  took 31 s (exact), 125 s (r0.7, per-molecule masks) and 74 s (tier 2) on 14 threads
  ([jobs/](jobs/)). The measured side is unchanged:
  - tier 1: the radius tool's deep list, post-filtered per condition (rerun here, identical to its record:
    [jobs/radius_dump.json](jobs/radius_dump.json));
  - tier 2: `AnalogueScorer.find` under tier 2's class-3 mask (3,118 of 3,172 molecules with analogues,
    [jobs/measured.json](jobs/measured.json)).
- **Tables** (`tables.py`). The channel's own steps run per arm.
  - **Arm 0** is `rankers/class3/table.py`'s worker unchanged.
  - **Arm 1** appends the best 10 ISDB structures not among the molecule's measured analogues, at provenance ranks 101
    to 110, with their (SIM, cosine, entropy, mass difference) in the analogue dict and the column `isdb_only`. The cap
    of 300 is unchanged.
  - Torch used 4 threads and the pool had 14 processes.
  - **Relatives' SMILES.** On tier 2 they come from the pool's `in_library` rows, which is how the registered training
    table was built. On tier 1 they come from `build/ranker/pool_A.parquet`.
  - **Tier 2's query embeddings** were computed here ([jobs/embed.json](jobs/embed.json); 2,157 s), because they are
    absent from the input root. A fresh embedding of tier 1's first 64 spectra matched the tier-1 cache exactly (max
    difference 0.0).
- **Tables built** ([jobs/cands_t2_class3.json](jobs/cands_t2_class3.json), [jobs/cands_t1_exact.json](jobs/cands_t1_exact.json),
  [jobs/cands_t1_r0.7.json](jobs/cands_t1_r0.7.json), [jobs/cands_t1_class1.json](jobs/cands_t1_class1.json)):

  | table | arm 0 rows | arm 1 rows | molecules with ISDB relatives | distinct ISDB relatives (of them library structures) |
  |---|---|---|---|---|
  | tier 2, class 3 | 142,965 | 181,073 | 3,096 | 17,825 (1,662) |
  | tier 1 dev, exact | 43,521 | 60,448 | 2,050 | 11,105 (979) |
  | tier 1 dev, r0.7 | 40,559 | 57,322 | 2,050 | 11,113 (978) |
  | tier 1 dev, class 1 | 48,149 | 64,381 | 2,050 | 11,119 (1,015) |

  No ISDB list at its depth of 200 fell short of 10 relatives after the measured keys were removed. On tier 2, arm 1's
  candidates hold the answer for 1,090 molecules against arm 0's 1,043.
- **Fits** (`fit.py`, [fit.json](fit.json)). Both arms used `rankers/class3/fit.py`'s parameters, folds, seeds and nested
  edit prior; the feature list is the only parameter.

  | arm | features | out-of-fold AUC | within-candidates MRR |
  |---|---|---|---|
  | arm 0 | 34 | 0.9687 | 0.7006 |
  | arm 1 | 35 | 0.9712 | 0.6942 |

  The flag `isdb_only` takes 0.04 % of arm 1's gain.
- **Readings** (`read.py`) follow the radius tool's arithmetic: the rule of `read_c3.json` (slots 2, 5 and 10,
  P >= 0.02, no gate), `core.select_radius` with the radius-hidden pool rows, and `core.reciprocal_rank`. Intervals come
  from 2,000 bootstrap resamples of molecules (seed 0), shared by every arm and condition.

## The reproduction checks ([repro_check.json](repro_check.json), [fit.json](fit.json), [jobs/oracle.json](jobs/oracle.json))

- **R1, the pipeline: passed.** Arm 0's tables under the registered `channel_c3.json` give 0.0446 (exact) and 0.0248
  (r0.7), with reach 235 and 152. Per molecule, the reciprocal rank, reach, rank by P and candidates taken differ in
  **0 molecules** in every group. Arm 0's candidate counts and labels also match the radius tool's per molecule. The
  oracle's arm 0 equals the radius tool's (444 and 345, 0 molecules differing).
- **R2, the fit: diagnostic.** Tier 2's arm-0 table has the registered table's 142,965 rows, 2,023 molecules with
  candidates, 1,043 with the answer and 1,068 answer rows, and the edit prior is identical. The refit is deterministic
  (two refits are identical) but **its trees differ from the registered ones**: out-of-fold AUC 0.9687 against 0.9683,
  and on the tier-1 dev candidates a mean |ΔP| of 0.0018 (max 0.32).
  - The trees diverge at their second level, on the ranker-score columns. This is consistent with tier 2's query
    embeddings being recomputed on this machine; the original cache is not in the input root.
  - The original tier-2 table is not available either, so the cause is probable, not proven.
- **R3, the refitted arm 0: passed.** It reads 0.0451 (exact) and 0.0249 (r0.7) against 0.0446 and 0.0248.
  - The tolerance was 0.0010 over all molecules.
  - Would-be A reads 0.0951 and 0.0567 against 0.0943 and 0.0563; B 0.0260 and 0.0087 against 0.0256 and 0.0091; 3
    0.0053 and 0.0007 against 0.0051 and 0.0007.
  - Reach is identical. The reciprocal rank differs in 21 molecules (exact) and 12 (r0.7).

  The comparison is paired between the two refits: both use this machine's tier-2 embeddings and the same procedure.

## The readings (tier 1 dev, 2,146 molecules; [readings.json](readings.json), [per_molecule.parquet](per_molecule.parquet))

#### Class-3 MRR under the channel's rule

| condition | group | arm 0 (refit) | arm 1 (refit) | arm 1 minus arm 0 | registered model on arm 1's tables |
|---|---|---|---|---|---|
| exact | all | 0.0451 [0.0393, 0.0512] | 0.0473 [0.0414, 0.0535] | **+0.0023 [+0.0005, +0.0043]** | 0.0465 (+0.0014 [-0.0001, +0.0031]) |
| exact | would-be A (894) | 0.0951 | 0.1009 | +0.0058 [+0.0011, +0.0105] | 0.0989 |
| exact | would-be B (242) | 0.0260 | 0.0252 | -0.0008 [-0.0025, 0.0000] | 0.0256 |
| exact | would-be 3 (1,010) | 0.0053 | 0.0052 | -0.0001 [-0.0006, +0.0003] | 0.0051 |
| r0.7 | all | 0.0249 [0.0204, 0.0296] | 0.0271 [0.0225, 0.0320] | **+0.0022 [+0.0009, +0.0037]** | 0.0264 (+0.0015 [+0.0001, +0.0030]) |
| r0.7 | would-be A | 0.0567 | 0.0620 | +0.0053 [+0.0019, +0.0089] | 0.0602 |
| r0.7 | would-be B | 0.0087 | 0.0087 | 0.0000 [0.0000, 0.0000] | 0.0091 |
| r0.7 | would-be 3 | 0.0007 | 0.0007 | 0.0000 [0.0000, 0.0000] | 0.0007 |

#### Reach, oracle reach, rank given reach, molecules taking candidates

| condition | group | real reach, arm 0 to arm 1 (gained, lost) | ISDB-only reached | oracle reach, arm 0 to arm 1 | rank given reach, arm 0 / arm 1 (difference) | taking candidates, arm 0 / arm 1 (difference) |
|---|---|---|---|---|---|---|
| exact | all | 235 to 250 (+15, -0) | 15 | 444 to 506 (+0.0289 [+0.0224, +0.0363]) | 0.816 / 0.811 (-0.005 [-0.029, +0.021]) | 28.0 % / 30.0 % (+1.91 [+0.84, +3.03]) |
| exact | would-be A | 205 to 220 (+15, -0) | 15 | 362 to 416 | 0.816 / 0.813 | 37.9 % / 39.5 % |
| exact | would-be B | 15 to 15 | 0 | 38 to 44 | 0.867 / 0.844 | 21.9 % / 25.2 % |
| exact | would-be 3 | 15 to 15 | 0 | 44 to 46 | 0.771 / 0.747 | 20.8 % / 22.7 % (+1.88 [+0.30, +3.47]) |
| r0.7 | all | 152 to 167 (+15, -0) | 15 | 345 to 416 (+0.0331 [+0.0256, +0.0410]) | 0.701 / 0.695 (-0.006 [-0.037, +0.022]) | 25.8 % / 28.0 % (+2.19 [+1.03, +3.36]) |
| r0.7 | would-be A | 139 to 154 (+15, -0) | 15 | 288 to 352 | 0.718 / 0.710 | 34.2 % / 36.0 % |
| r0.7 | would-be B | 5 to 5 | 0 | 25 to 30 | 0.867 / 0.867 | 19.0 % / 22.7 % |
| r0.7 | would-be 3 | 8 to 8 | 0 | 32 to 34 | 0.315 / 0.302 | 20.0 % / 22.2 % (+2.18 [+0.59, +3.76]) |

#### Novelty (shared bins [0,0.3) / [0.3,0.5) / [0.5,0.7) / [0.7,0.85) / [0.85,1], median; `novelty` in readings.json)

The evaluated set is the same for both arms. `nn_lib` is the radius tool's. "Library or ISDB" is the nearest visible
structure over both (information).

| condition | group | nn_lib | nearest visible ISDB | library or ISDB |
|---|---|---|---|---|
| exact | all | 1 / 17 / 53 / 24 / 6; 0.63 | 4 / 31 / 45 / 15 / 6; 0.57 | 0 / 14 / 51 / 26 / 9; 0.64 |
| exact | would-be A | 1 / 21 / 38 / 30 / 10; 0.65 | 6 / 35 / 24 / 22 / 13; 0.57 | 1 / 16 / 36 / 32 / 16; 0.68 |
| exact | would-be B | 1 / 26 / 41 / 25 / 7; 0.63 | 10 / 53 / 24 / 11 / 2; 0.43 | 0 / 25 / 40 / 28 / 7; 0.64 |
| exact | would-be 3 | 0 / 11 / 68 / 19 / 2; 0.62 | 0 / 21 / 67 / 11 / 0; 0.58 | 0 / 9 / 67 / 21 / 3; 0.63 |
| r0.7 | all | 1 / 18 / 81 / 0 / 0; 0.61 | 4 / 31 / 66 / 0 / 0; 0.56 | 0 / 14 / 85 / 0 / 0; 0.62 |
| r0.7 | would-be A | 1 / 23 / 75 / 0 / 0; 0.61 | 6 / 35 / 59 / 0 / 0; 0.56 | 1 / 17 / 82 / 0 / 0; 0.63 |
| r0.7 | would-be B | 1 / 29 / 71 / 0 / 0; 0.60 | 10 / 53 / 37 / 0 / 0; 0.43 | 0 / 28 / 72 / 0 / 0; 0.61 |
| r0.7 | would-be 3 | 0 / 11 / 89 / 0 / 0; 0.62 | 0 / 21 / 78 / 0 / 0; 0.58 | 0 / 9 / 91 / 0 / 0; 0.62 |

#### Where the difference comes from ([gained.json](gained.json), post hoc, information)

| condition | MRR difference | from newly reached | from the rest | newly reached | put in by the rule | first by P |
|---|---|---|---|---|---|---|
| exact | +0.0023 | +0.0025 | -0.0002 | 15 | 12 | 9 |
| r0.7 | +0.0022 | +0.0018 | +0.0004 | 15 | 9 | 7 |

- **Who is newly reached.** All 30 newly reached cases are would-be A molecules; 13 of the molecules are newly reached at
  both conditions.
- **Their relatives.** The answer-making relatives are ISDB structures, and in 13 of 15 molecules at exact none of them
  has a measured spectrum. Their entropy similarity to the query is 0.34 to 0.64, and they sit one or two edits away,
  mostly methylation, methoxylation and hydroxylation.
- **The previously reached molecules** move both ways: their reciprocal rank rises in 11 and falls in 13 at exact. That
  is the refit's difference, not new reach.

## Cost proxy ([class1.json](class1.json))

These are tier-1 dev molecules under the class-1 mask: the library's class-1 visible rows, every ISDB row visible, each
arm's refitted model, the same rule, and no forbidden keys. A molecule takes candidates when at least one candidate
survives the pool-row check.

| group | arm 0 | arm 1 | difference |
|---|---|---|---|
| all | 26.4 % | 28.4 % | +2.05 [+0.89, +3.31] |
| would-be A | 31.2 % | 33.3 % | +2.13 [+0.11, +4.14] |
| would-be B | 28.9 % | 33.1 % | +4.13 [+0.83, +7.85] |
| would-be 3 | 21.5 % | 23.0 % | +1.49 [-0.10, +3.07] |

The class-1 MRR cost itself was not read (it needs poolstruct's served lists).

## Exposure and leakage

- **The answers' own ISDB spectra are hidden** (audits and tests above), with tautomer records and, at r0.7, every
  structure within the radius.
- **What remains is CFM-ID's training.** CFM-ID 4 was fitted on METLIN, so ISDB spectra of structures related to
  benchmark molecules may echo measured spectra that CFM-ID saw.
  - A relative's simulated spectrum may resemble the query more than a simulation of a never-measured chemotype would.
  - The relatives' spectral quality, and so their rank in the ISDB search, may therefore be inflated for METLIN
    chemotypes.
  - This cannot be measured here, since METLIN is banned data. It bears on would-be A (natural products), where the
    whole gain sits.
- **Ranker features.** Tier-1 molecules are excluded from the contrastive ranker's training, so arm 1's ranker features
  stay exposure-free. No GLACIER, MIST or DreaMS feature enters the channel.
- **The final slice was never read**: tier-1 sets are `rankers.realistic.dev_mask`'s.

## Limits

- **One candidate, read once.** K = 10, ranks after the measured search's depth, and the flag were fixed in advance and
  not tuned.
- **Arm 1 changes the tier-2 training table as well as the reading tables.** The comparison is therefore of two refitted
  channels, as pre-registered. The registered model read on arm 1's tables is information: +0.0014 [-0.0001, +0.0031] at
  exact.
- **The refit does not reproduce the registered trees** (R2). The arms are paired with each other, not with
  `channel_c3.json`.
- **The would-be-B and would-be-3 readings rest on 15 and 8 reached molecules.** ISDB's structures are LOTUS natural
  products: no would-be-3 answer and one would-be-B answer has an ISDB spectrum, and ISDB adds no reach for them.
- **Serving would need extra work**:
  - ISDB references shipped, about 240 MB per the earlier ISDB dataset;
  - an ISDB search per query, about 31 s for 5,204 spectra on 14 threads;
  - extra relatives and a 35th feature in `predict/class3/channel.py`.

  None of that is built here.

## Recommendation

- **Merge the track as tooling and evidence**: the package, the tests and this record. Do **not** change the served channel
  or register a variant on this evidence alone.
- **The effect is small.** The pre-registered bar is met, but the effect is +0.0022 class-3 MRR on the dev set, about
  +0.0007 on the board at a class-3 share of 0.3. That is far below the board's 0.03 noise floor and below what even the
  hidden test's own class 3 can resolve (0.05 to 0.09; `docs/evaluation/class3-evaluation.md`).
- **It is confined to natural products.** The gain sits entirely in would-be A, where ISDB's LOTUS coverage lies, and is
  zero on the would-be-3 proxy.
- **It costs.** Arm 1 takes candidates for about 2 points more molecules in every class.
- **No GPU follow-up is justified by this result.**
- **Revisit with ISDB's Wikidata set or simulations of non-LOTUS structures.** ISDB's Wikidata set (about a million
  structures), or simulated spectra of structures outside LOTUS, would test whether a wider simulated library reaches
  would-be B or would-be 3. The oracle shows that the relatives exist for natural products: ISDB raises the perfect-retrieval
  reach of would-be A from 362 to 416.
