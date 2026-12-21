# Experiment 2: calibrating the radius view to independent novelty evidence, and power

Assignment `c3-radius`. The panels were frozen and the method committed before any panel was read
([PREREGISTRATION.md](PREREGISTRATION.md), commit `0760a4b`). Records: [calibration.json](calibration.json) (the
pre-registered readings), [calibration_posthoc.json](calibration_posthoc.json) and [board_by_reading.json](board_by_reading.json)
(**post hoc**, written after `calibration.json` was read; labelled below), [panels/](panels/) (the frozen selections with
their sha256 in `panels.json`), `novelty_R1_dev.parquet` and `novelty_R2_dev.parquet` (per molecule). Code:
`benchmark/class3_radius/panels.py`, `calibrate.py`, `posthoc.py`.

## In short

- **The independent references are closer to known structures than the benchmark's class-3 set, not further.** The
  median nn_lib is 0.88 for R1 (naturally absent: no CID, not in COCONUT) and 0.91 for R2 (CID > 165 M, against the
  pre-cutoff world), against 0.62 to 0.65 for tier 1's dev groups under the standard class-3 condition
  (`calibration.json`, `references`; `exp1/readings.json`). 58 % of R1 and 61 % of R2 have a library structure at
  Tanimoto >= 0.85; 6 % of the tier-1 dev set does.
- **So the pre-registered post-stratification raises the class-3 expectation instead of lowering it**: 0.1293 [0.1061,
  0.1536] under R1 and 0.1219 [0.0991, 0.1465] under R2, against the uncalibrated exact reading 0.0446.
- **But its key assumption fails**, by the pre-registered test: within the same nn_lib bin, would-be-A molecules read far
  higher than would-be-3 molecules (+0.135 [+0.110, +0.160] in [0.7, 0.85), +0.102 [+0.009, +0.182] in [0.85, 1.0],
  bins that carry 33 % and 58 % of R1's weight). By the pre-registered rule the calibrated value is therefore reported as
  conditional on the molecule mix, bounded by the group-only calibrations: **0.060 to 0.168 under R1, 0.060 to 0.156 under
  R2** (post hoc for the would-be-3 bound, below).
- **The references are not test-like either** (post hoc, `calibration_posthoc.json`): 45 % of R1 and 55 % of R2 are
  acyclic (tier-1 dev: 5 %); a third of R1 and 39 % of R2 have a library neighbour with an *identical* Morgan
  fingerprint, which on inspection are chain-length homologues (lipids, fatty-acyl esters, N-acyl conjugates, where
  radius-2 bits saturate); 97 % of R1's nearest neighbours come from the same library source (deposited series).
  Restricted to cyclic molecules without an identical-fingerprint neighbour, R1 calibrates to 0.1112 [0.094, 0.130] and
  R2 to 0.0752 [0.062, 0.089]; the would-be-3-only bounds there are 0.044 and 0.027.
- **Implied board** (`board_by_reading.json`, p2B 0.2): at p3 0.3, +0.0338 (R1) and +0.0316 (R2) pre-registered; +0.0284
  and +0.0176 restricted; +0.013 at the would-be-3-only bounds; against +0.0084 for the exact reading and +0.0024 for r0.7.
  At p3 0.1 every reading is between -0.0046 and +0.0118.
- **Power**: to resolve a class-3 difference of 0.03 at 80 % power needs about **400 class-3 molecules** under the
  calibrated distributions (sd per molecule 0.214 and 0.210) and 173 under the exact reading's (sd 0.141). The hidden
  test's 40 to 148 class-3 molecules (p3 0.1 to 0.37 of 400) can resolve only differences of about 0.05 to 0.09.
- **Tier C**: 690 of the 1,010 would-be-3 answers are themselves multiplex structures, and 926 have another multiplex
  structure at Tanimoto >= 0.7 (median 0.84). Tier C's +0.12 came from the answers' own structures; every radius
  condition hides those, so the radius view would have read that gain as identity- and proximity-driven, consistent with
  the board.
- **Standing rule (recommendation)**: report class 3 under the exact condition **and at r0.7**, each with the evaluated
  set's nn_lib distribution beside R1's and R2's; quote the calibrated value only as a range over molecule mixes. Do not
  replace the exact reading by a single calibrated number (details below).

## The reference panels

Definitions, funnel and sizes: [PREREGISTRATION.md](PREREGISTRATION.md) and `panels/panels.json`. R1: 6,201 molecules,
3,094 dev; R2: 1,868, 904 dev. Both exclude multiplex products, enveda-180 compounds and the benchmark tiers. Every
molecule of both is a library molecule outside the exclusion lists, so **probably a training positive of the
contrastive ranker**: only structural, exposure-free diagnostics were read on them, and the channel was not run on them.

| set | n | nn_lib: [0, 0.3) / [0.3, 0.5) / [0.5, 0.7) / [0.7, 0.85) / [0.85, 1.0] | nn_lib median | nn_poolA median | scaffold seen / unseen / acyclic |
|---|---|---|---|---|---|
| R1 dev (spec `self`) | 3,094 | 0.2 / 1.1 / 7.7 / 33.0 / 58.1 % | 0.879 | 0.880 | 1,653 / 55 / 1,386 |
| R2 dev (spec `r2:165000000`) | 904 | 0.1 / 7.1 / 13.6 / 18.7 / 60.5 % | 0.911 | 0.932 | 350 / 56 / 498 |
| tier-1 dev, standard condition | 2,146 | 0.5 / 16.7 / 52.7 / 24.0 / 6.2 % | 0.627 | 0.711 | 1,584 / 455 / 107 |
| would-be A | 894 | 1.0 / 20.8 / 38.4 / 29.6 / 10.2 % | 0.645 | 0.784 | 691 / 162 / 41 |
| would-be B | 242 | 0.8 / 25.6 / 41.3 / 25.2 / 7.0 % | 0.633 | 0.688 | 182 / 52 / 8 |
| would-be 3 | 1,010 | 0.0 / 10.9 / 68.0 / 18.6 / 2.5 % | 0.619 | 0.669 | 711 / 241 / 58 |

(R1 and R2 from `calibration.json` `references`; tier 1 from `exp1/readings.json`, condition `exact`.)

Two reasons the tier-1 set looks more novel: the standard condition hides the whole tier at once (each molecule's
tier-1 siblings with it), while the brief's R1 hides only the molecule itself; and library-held "novel" molecules arrive
in deposited series whose members are each other's nearest neighbours.

## The calibration (pre-registered, `calibration.json`)

Observations: 15,022 (molecule, condition) readings of experiment 1, 4,647 (molecule, bin) cells; molecules per bin
26 / 2,122 / 1,741 / 625 / 133, so no bin was merged. Within-bin MRR: 0.000, 0.004, 0.023, 0.092, 0.167.

| reference | calibrated class-3 MRR | sd per molecule | sensitivity: exact observations only | stratified by nn_poolA | would-be A only | would-be 3 only |
|---|---|---|---|---|---|---|
| R1 | **0.1293 [0.1061, 0.1536]** | 0.214 | 0.1362 [0.1131, 0.1603] | 0.0936 [0.0787, 0.1095] | 0.1682 [0.1361, 0.1994] | NaN (see below) |
| R2 | **0.1219 [0.0991, 0.1465]** | 0.210 | 0.1272 [0.1040, 0.1527] | 0.0938 [0.0791, 0.1103] | 0.1555 [0.1255, 0.1886] | NaN |
| uncalibrated (exact) | 0.0446 | 0.141 | | | | |

The pre-registered would-be-3-only variant used the headline's bin merge, which leaves would-be 3 with no molecule in
[0, 0.3) while R1 and R2 put 0.16 % and 0.11 % there: it returned NaN. **Post hoc** (`calibration_posthoc.json`,
`group_bounds`), each group's own merge (the pre-registered rule applied to its counts): would-be 3 only 0.0600 [0.0183,
0.1099] under R1 and 0.0601 [0.0204, 0.1119] under R2; would-be B only 0.0530 and 0.0467.

**The assumption test** (`calibration.json`, `assumption`; merged bins 0 to 4 = the five nn_lib bins):

| bin | would-be A minus would-be 3 | would-be A minus would-be B | natural (exact) minus radius-induced |
|---|---|---|---|
| [0.3, 0.5) | +0.0089 [+0.0050, +0.0133] | +0.0071 [+0.0016, +0.0124] | +0.0018 [-0.0033, +0.0077] |
| [0.5, 0.7) | +0.0577 [+0.0475, +0.0690] | +0.0510 [+0.0380, +0.0638] | -0.0069 [-0.0136, 0.0000] |
| [0.7, 0.85) | **+0.1350 [+0.1100, +0.1602]** | +0.1065 [+0.0674, +0.1431] | +0.0119 [-0.0095, +0.0349] |
| [0.85, 1.0] | **+0.1019 [+0.0088, +0.1819]** | +0.0789 [-0.0413, +0.1806] | +0.0182 [-0.0350, +0.0744] |

How the novelty arose (a natural absence against a hidden radius) makes no detectable difference within a bin; what the
molecule is makes a large one. The pre-registered failure condition (a group difference above 0.03 with its interval
excluding 0, in a bin carrying more than 20 % of a reference's weight) holds in [0.85, 1.0] for both references (58 %
and 61 % of their weight) and in [0.7, 0.85) for R1 (33 %; R2 puts 19 % there).

## What the references are made of (post hoc, `calibration_posthoc.json`)

| | R1 dev | R2 dev | tier-1 dev |
|---|---|---|---|
| acyclic | 44.8 % | 55.1 % | 5.0 % |
| nearest library structure has an identical fingerprint | 33.5 % | 39.5 % | 2.1 % |
| nearest library structure from the same library source | 96.7 % | 85.8 % | |
| main sources | gnps 2,703, spectraverse 371 | gnps 396, spectraverse 344, msdial 111, massbank 43 | |

Sampled identical-fingerprint pairs are chain-length homologues: N-alkyl amino acids, N-acyl histamines, fatty-acyl
esters, triacylglycerols and ether phosphocholines differing by CH2 units (Morgan radius-2 bits saturate on long chains),
at the same mass in under 2 % of cases. The test's class 3 is natural-product-like; these panels are mostly not.

| restricted reference | n | nn_lib median | calibrated MRR | would-be A only | would-be 3 only | board p3 0.3, p2B 0.2 | molecules for power 0.8 |
|---|---|---|---|---|---|---|---|
| R1, cyclic | 1,708 | 0.850 | 0.1215 [0.1019, 0.1434] | 0.1619 | 0.0533 | +0.0315 | 384 |
| R1, cyclic, no identical fingerprint | 1,394 | 0.824 | 0.1112 [0.0940, 0.1297] | 0.1541 | 0.0439 | +0.0284 | 362 |
| R2, cyclic | 406 | 0.764 | 0.0824 [0.0682, 0.0978] | 0.1173 | 0.0327 | +0.0197 | 289 |
| R2, cyclic, no identical fingerprint | 374 | 0.734 | 0.0752 [0.0623, 0.0888] | 0.1105 | 0.0274 | +0.0176 | 268 |

## The implied board (`calibration.json` `board`, `board_by_reading.json`)

0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped) + p3 d(class 3), the costs as recorded in `read_c3.json`
(-0.0055, -0.0053, -0.01235): -0.0050 before the class-3 term at p2B 0.2. The intervals carry only the class-3 term's
bootstrap. The exact row reproduces `read_c3.json`'s `expected_board`.

| class-3 term (p2B 0.2) | d(class 3) | p3 0.1 | p3 0.2 | p3 0.3 | p3 0.37 |
|---|---|---|---|---|---|
| exact (recorded) | 0.0446 | -0.0005 | +0.0039 | +0.0084 | +0.0115 |
| r0.7 | 0.0248 | -0.0025 | -0.0000 | +0.0024 | +0.0042 |
| r0.5 | 0.0039 | -0.0046 | -0.0042 | -0.0038 | -0.0036 |
| scaffold | 0.0158 | -0.0034 | -0.0018 | -0.0003 | +0.0008 |
| R1 calibrated (pre-registered) | 0.1293 | +0.0079 [+0.0056, +0.0104] | +0.0209 [+0.0162, +0.0257] | +0.0338 [+0.0268, +0.0411] | +0.0428 [+0.0343, +0.0518] |
| R2 calibrated (pre-registered) | 0.1219 | +0.0072 [+0.0049, +0.0097] | +0.0194 [+0.0148, +0.0243] | +0.0316 [+0.0247, +0.0390] | +0.0401 [+0.0317, +0.0492] |
| R1 / R2 would-be-3-only bound (post hoc) | 0.0600 / 0.0601 | +0.0010 | +0.0070 | +0.0130 | +0.0172 |
| R2 cyclic, no identical fingerprint (post hoc) | 0.0752 | +0.0025 | +0.0100 | +0.0176 | +0.0228 |
| its would-be-3-only bound (post hoc) | 0.0274 | -0.0023 | +0.0005 | +0.0032 | +0.0051 |

The full p2B grid is in `calibration.json`.

## Power (`calibration.json` `power`)

n = ((1.96 + 0.84) sd / 0.03)^2, the per-molecule difference distributed as the channel's reciprocal rank against a base
that reads 0 (a second method with gains and losses on the same molecules would need more):

| distribution | sd per molecule | molecules for 0.03 at power 0.8 | for a 95 % half-width of 0.015 | detectable at 100 / 148 / 400 / 1,010 / 2,146 |
|---|---|---|---|---|
| R1 calibrated | 0.214 | 400 | 782 | 0.060 / 0.049 / 0.030 / 0.019 / 0.013 |
| R2 calibrated | 0.210 | 385 | 753 | 0.059 / 0.048 / 0.029 / 0.019 / 0.013 |
| exact (uncalibrated) | 0.141 | 173 | 338 | 0.039 / 0.032 / 0.020 / 0.012 / 0.009 |

A difference of 0.03 in class 3 is about 0.01 on the board at p3 0.3, a third of the board's 0.03 noise floor
(`POLICY.md`). The judge's 148-molecule NP panel resolves about 0.03 to 0.05; the 1,010-molecule multiplex panel and the
dev set resolve 0.01 to 0.02.

## Consistency with the board: tier C (`calibration.json` `consistency`)

| group | nn_lib median (standard) | nn_poolA median | answer is itself a multiplex structure | nearest other multiplex structure: median; >= 0.7; >= 0.9 |
|---|---|---|---|---|
| would-be 3 (1,010) | 0.619 | 0.669 | 690 | 0.841; 926; 234 |
| would-be A (894) | 0.645 | 0.784 | 68 | 0.341; 92; 18 |
| would-be B (242) | 0.633 | 0.688 | 39 | 0.405; 62; 18 |

Under the standard condition the would-be-3 answers look moderately novel against the library and tier-A pool (medians
0.62 and 0.67), because the condition hides the tier's own multiplex siblings. Tier C put the multiplex structures in the
pool, and 690 of these answers are among them: its +0.12 class-3 gain (+0.26 on the proxy) needed the answer's own
structure, which the standard condition did not hide in tier C. **Every radius condition hides it** (Tanimoto 1 >= t),
and r0.7 also hides the nearest other multiplex structure for 926 of the 1,010. The radius view would have read tier C's
gain as identity- and proximity-driven, and expected about none of it on a test whose class 3 is not the multiplex
program, which is what the board showed (public 0.401 against 0.404).

## The pre-registered decisions

- **Standing rule**: both calibrated lower limits (0.1061, 0.0991) are at or above 0.8 x 0.0446 = 0.0357, so the rule says
  the exact reading stands as the class-3 reference with the radius curve as a footnote. The assumption-failure rule
  also triggered: the calibrated value is conditional on the molecule mix, with bounds 0.060 to 0.168 (R1) and 0.060 to
  0.156 (R2); the lower bounds are still above 0.0357.
- **The channel's board case**: the calibrated board at p3 0.3, p2B 0.2 is +0.0338 (R1) and +0.0316 (R2), above zero:
  the adoption on the exact reading survives calibration (the channel stays not a submission candidate).

## Recommendation: a standing reporting rule for class 3

1. **Report two class-3 readings: exact and r0.7.** Exact stays the reference (it reproduces history and is what the
   pre-registered rule keeps). r0.7 is the stress reading: it matches a radius other teams use (forum, below), sits where
   the would-be-A reading keeps 0.60 of itself (experiment 1), and its novelty (every nn_lib below 0.7) is beyond both
   independent references. Report the scaffold variant when a method edits scaffolds.
2. **Always put the evaluated set's shared novelty diagnostics beside R1's and R2's** (the table above). A class-3 reading
   on a set whose nn_lib sits far from the references is not test-like.
3. **Quote calibrated values only as a range over molecule mixes** (here 0.03 to 0.17 depending on the reference and the
   mix), never as a single number, while the within-bin assumption fails across molecule types.
4. **Size class-3 panels for at least about 400 molecules** when the question is a 0.03 difference.

What the evidence does **not** support: the hypothesis that the exact condition overstates the class-3 expectation.
Against independent library-held novel molecules the benchmark's class-3 set is, if anything, more novel than the
references. Whether the hidden test's class-3 molecules have close library analogues is unknown; the references here
are biased towards deposited series, and only a cohort of measured, truly absent natural products (the judge's
unavailable "naturally-absent-independent" panel) can settle it.

## External context (unverified participant claims, relayed by the manager)

Kaggle forum: one team validates class 3 by hiding every structure with Tanimoto >= 0.7 to the answer (discussion
748524), which is r0.7 here; another reports that deleting only the true structure and generating derivatives overstated
recovery about three times against molecules truly absent from the databases (743254); the host said class 3 is absent
from both PubChem and COCONUT (742274), R1's definition. The second claim is in tension with this experiment's
references. A threefold overstatement would put the test-like reading near 0.015, between r0.7 (0.0248) and r0.6 (0.0134). The difference
may lie in the molecule mix (the within-bin test shows it dominates) or in that team's deletion (the true structure only;
the benchmark hides the whole tier). None of these claims is evidence here.

## Limits

- **The references are library molecules**, measured because someone deposited them, mostly in series (97 % of R1's
  nearest neighbours share its source). Their proximity to the library is an upper estimate of a novel test molecule's.
- **R2's cutoff is approximate**: CID 165,000,000 for 1 January 2024, not dated against PubChem.
- **Post-stratification on nn_lib alone fails** across molecule types; the bounds use tier-1 groups that may not span the
  test's mix.
- **The calibration reuses experiment 1's observations across conditions.** A molecule contributes to up to five bins;
  the bootstrap resamples molecules with all their cells.
- **Only the dev halves were read**; the confirmation halves (3,107 and 964 molecules) are untouched.
- **Exposure**: every reference molecule is probably a ranker training positive, so no channel reading was made on them;
  the tier-1 readings that were reweighted are free of that exposure.
