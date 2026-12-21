# Experiment 2 pre-registration: calibrating the radius view to independent novelty evidence, and power

Committed after experiment 1 (`EXP1_DONE`) and after the two reference panels were frozen, before any panel's novelty
is computed or any calibration applied (assignment `c3-radius`, `build/lab/task.md`).

## The reference panels (frozen: `panels/R1.csv`, `panels/R2.csv`, `panels/panels.json` with their sha256)

Built by `benchmark/class3_radius/panels.py` from structures and database flags only (no method output):

- **R1, naturally absent.** Library molecules (metric keys of `combined.parquet`) whose tier-A pool row has no PubChem
  CID (`cid` -1) and is not in COCONUT; exact mass 157 to 1,159 Da; at least one spectrum with one of the test's ten
  adducts (`clean.adducts.TEST_ADDUCTS`); RDKit NP-likeness > 0 (`predict.scorers.poolprior.structure_features`); not a
  multiplex-program product (metric key or InChIKey block among the structures of `data/gnps_multiplex`, parsed with
  `clean.readers`); not an enveda-180 compound (any library row with `ingest_lib` enveda-180). Its novelty is computed
  against everything but itself (spec `self`).
- **R2, recently published.** Library molecules whose PubChem CID is above 165,000,000 (the brief's approximation of the
  CID at 1 January 2024; not dated here), not in COCONUT, NP-like, in the mass range, neither multiplex nor enveda-180
  (the same exclusions as R1, so that the two differ in how the novelty arose). Its novelty is computed only against
  structures dated at or before the cutoff: tier-A rows with 0 < CID <= 165,000,000, or without a CID but in COCONUT
  (spec `r2:165000000`), the molecule itself excluded.
- Both leave out the benchmark tiers' molecules (tier 1, its final slice included, and tier 2), so that the
  references are independent of experiment 1's observations. Split: `dev` when the first byte of sha256("c3-radius-exp2:" + key) is even,
  else `confirmation`. **Only `dev` is read in this session**; the confirmation parts are never read.
- Exposure is recorded per molecule (`exposure` column): a benchmark tier, excluded from representation training, or
  "probably a ranker training positive". Only exposure-free diagnostics are read on these panels (nn_lib, nn_poolA,
  scaffold_seen); no method is run on them.

**Sizes** (`panels/panels.json`): R1 6,201 molecules (3,094 dev, 3,107 confirmation; from
14,930 without CID or COCONUT in range with a test adduct: 13,726 not multiplex, 8,922 not
enveda-180, 8,602 outside the benchmark tiers, 6,201 NP-like); R2 1,868 (904 dev,
964 confirmation; from 3,861 with CID > 165,000,000 not in COCONUT in range: 3,795,
2,665, 2,591, 1,868). sha256: R1 `de84af788a745ee9f7b696825c6ddb7e4a57beccc32fc69d566b40118dba704d`, R2 `c53cbf66060e6f0a76bd0ed8eac8951a64b9a134edae6069d9db294b2b633146`. Every molecule of both is
"probably a ranker training positive" (a library molecule outside the exclusions), which is why only structural
diagnostics are read on them.

## The calibration (`benchmark/class3_radius/calibrate.py`)

1. **Observations**: experiment 1's per (dev molecule, condition) readings, all seven conditions
   (`exp1/per_molecule.parquet`), each with that condition's `nn_lib` (`exp1/novelty_per_molecule.parquet`).
2. **Within-bin MRR**: per (molecule, `nn_lib` bin) the mean reciprocal rank of its observations in the bin (a molecule
   counts once per bin however many conditions put it there); per bin the mean over its molecules. Bins [0, 0.3),
   [0.3, 0.5), [0.5, 0.7), [0.7, 0.85), [0.85, 1.0]. A bin with fewer than 20 molecules is merged into the next higher
   bin (the top bin into the next lower one), and the same merge is applied to the panels' weights.
3. **Reweighting**: the calibrated class-3 MRR under R = sum over bins of (R's dev share in the bin) x (the bin's MRR).
4. **Intervals**: 2,000 bootstrap resamples (seed 0), drawing tier-1 molecules (each with all its observations:
   clustered by molecule) and R's molecules independently; 95 % percentile intervals.
5. **Reported against** the uncalibrated exact reading +0.0446 (`exp1`).

**The key assumption**: given the nearest-analogue (`nn_lib`) bin, the channel's reading does not depend on how the
novelty arose (a hidden radius, a natural absence or a recent publication). **Tests**, reported as information:
within each merged bin, the MRR of would-be A minus would-be 3 and minus would-be B, and of natural observations
(the exact condition) minus radius-induced ones, with bootstrap intervals. **Sensitivity**, reported beside the
headline: the calibration from the exact observations only, from would-be A only and from would-be 3 only (the
headline's bin merge), and stratified by `nn_poolA` instead of `nn_lib`.

## The board, the power and the consistency check

- **Implied board effect** at p3 in {0.1, 0.2, 0.3, 0.37} and p2B in {0, 0.1, 0.2, 0.3}: 0.19 d(class 1) + 0.28
  d(would-be A) + p2B d(regrouped, the mean of kept and resampled) + p3 d(class 3), the costs as recorded in
  `results/rankers/class3/read_c3.json` (-0.0055, -0.0053, mean of -0.0122 and -0.0125; not recomputed; the recorded
  weights, unnormalised, as its `expected_board`), d(class 3) the calibrated MRR. The interval carries the class-3 term's
  bootstrap only (the costs are fixed at their recorded points).
- **Power**: the class-3 molecules a panel needs to resolve a class-3 difference of 0.03 (about 0.01 on the board at p3
  0.3) at alpha 0.05 two-sided and power 0.8, n = ((1.96 + 0.84) sd / 0.03)^2, the per-molecule sd that of the
  channel's reciprocal rank (its difference against a base that reads 0) under each reference's calibrated mixture and
  under the uncalibrated exact reading; the detectable difference at 100, 148, 400, 1,010 and 2,146 molecules.
- **Consistency with the board** (tier C): the would-be-3 dev group's `nn_lib` and `nn_poolA` under the standard
  condition, how many of their answers are themselves multiplex structures, and their nearest other multiplex structure.
  Statement: whether a radius condition would have read tier C's +0.12 class-3 gain as proximity- (or identity-)driven.

## What would change a decision

- **The standing reporting rule.** If both calibrated MRRs (R1 and R2) have upper 95 % limits below half the exact
  reading (0.0223), exact-only class-3 readings overstate the test-like expectation by at least two, and the rule
  becomes "report exact and the calibrated radius reading (and the radius t whose reading is closest to the calibrated
  one)"; if both lower limits are at or above 0.8 x 0.0446 (0.0357), the exact reading stands as the class-3 reference
  with the radius curve as a footnote; otherwise the rule reports exact, the calibrated value under both references, and
  a fixed radius.
- **The channel's board case.** If the calibrated board at p3 0.3, p2B 0.2 is at or below zero under both references,
  the class-3 channel's adoption on the exact reading (+0.0084) does not survive calibration (information for the
  manager; the channel stays not a submission candidate either way).
- **Assumption failure.** If a within-bin difference between tier-1 groups exceeds 0.03 with its interval excluding 0 in
  a bin that carries more than 20 % of a reference's weight, the calibrated value is reported as conditional on the
  group mix, with the would-be-A-only and would-be-3-only calibrations as its bounds.

## External context (unverified participant claims, from the manager)

Kaggle forum: one team builds class-3 validation by hiding every structure with Tanimoto >= 0.7 to the answer
(discussion 748524); another reports that deleting only the true structure and generating derivatives overstated
recovery about three times against molecules truly absent from the databases (743254); the host said class 3 is absent
from both PubChem and COCONUT (742274), which is R1's definition. Cited as context only; none is evidence here.
