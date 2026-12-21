# Pre-merge review of `exp-w5-reach-v3-placement`: not finished

**This is not a `PASS`.** A fresh read-only reviewer started the pre-merge review of commit `54958a34` on
3 December 2026. The user stopped the round at 01:00 UTC, and the reviewer handed back what it had. It gave no
verdict. A new pre-merge review is still owed before the locked external read and before the merge. These notes say
what that review can build on and what it must still do.

## What the reviewer verified

- **The numbers match the worker's.** The reviewer scored the saved ranked lists with its own script, in `noref`,
  against `live_v1_reachv2` (the intervals are the same with bootstrap seeds 7 and 2026):

  | Slice | Paired difference, Net@25% | 95% interval | Better / worse |
  |---|---:|---|---|
  | `np_annotated` | +0.0045 | [+0.0036, +0.0054] | 135 / 8 |
  | `enveda_0_4` | +0.0072 | [+0.0047, +0.0101] | 34 / 1 |
  | `timsbench` | +0.0015 | [0.0000, +0.0044] | |
  | `np_cho` | +0.0033 | [+0.0023, +0.0043] | |
  | `dev_pubchem_only` | −0.0008 | [−0.0017, +0.0002] | 7 / 13 |

  `twins` gives +0.0044 on `np_annotated` and +0.0072 on `enveda_0_4`. With the answer deleted, Hit@25 falls from
  47.67% to 46.98% on `np_annotated` and from 15.77% to 13.17% on `dev_pubchem_only`. The shipped policy on the
  out-of-fold models gives +0.0063 [+0.0053, +0.0074] on `np_annotated` and +0.0106 on `enveda_0_4`.
- **The judge agrees.** `judge.py lao --tier dev04 --no-log` for the kept variant and the baseline, in `noref` and
  `twins`: all four records are identical to the saved JSON files, and all four say `KEEP`.
- **No generated candidate is at place 1.** In all 248 saved ranked lists (16 variants, both conditions, both modes):
  0 at place 1, at most 2 per molecule in the first 25, ranks contiguous. With the answer present, place 1 is the same
  key as in the baseline for 3,390 of 3,390 molecules, and the known candidates keep their order.
- **Per fold, the measured gain looks conservative.** On folds 0, 2 and 3 the nested out-of-fold choice gains +0.0076,
  +0.0085 and +0.0058 on `np_annotated`, and the shipped policy gains +0.0072, +0.0074 and +0.0055. On folds 1 and 4
  the nested choice chose no tier (+0), and the shipped policy gains +0.0045 and +0.0071. On `dev_pubchem_only` the
  loss sits in folds 2 and 3 (−0.0029 and −0.0026).
- **No leakage found.** The inner training folds in `placement_selection.json` never contain the held-out fold or the
  scored fold. Training and selection use folds 0–4 only; the 32 `external_check` molecules are excluded. The held-out
  list maps to 488 primary answer keys (579 with aliases), and none is an answer of the 3,370 molecules of folds 0–4.
  Every dataset read is a development dataset, behind the CASMI lock.
- **The model files are sound.** The four SHA-256 digests and sizes equal those of the record. The 42 features, in
  order, equal schema v1 and the Reach v2 file. The monotone constraints in the JSON trees and in the joblib file equal
  the expected vector. The smallest monotone weight is 0.0. The JSON trees equal the scikit-learn model exactly (largest
  difference 0.0 on 35,010 rows, NaN rows included). The loader returns `NumpyHGBClassifier` for the new folder and
  still unpickles joblib for the Reach v2 folder. The saved policy is 0.16 / 0.70 / 0.90 / 1.5, with
  `min_sp_minus_maxk` −3.0 as in Reach v2.
- **The existing profiles do not change.** The unchanged code, compared by syntax tree, equals `main`. The live stage
  changes only where it passes the tier options and picks the feature schema. The shorter `parse_set_override(s)` gives
  the same result as `main` on 9,544 edge cases and on repeated keys. All 14 profiles of `main` resolve identically; the
  new profile differs from Reach v2 in exactly 5 values.
- **The tier code cannot put a generated candidate at place 1, by construction.** The earliest place is place 2; the
  code never inserts before the first known candidate; at most 2 are admitted; a generated candidate goes after the last
  library hit; place 2 needs both the probability and the margin, and a tie goes to the known candidate; a missing
  probability or score means the candidate is skipped; a molecule with 1 or 2 known candidates behaves as before.
- **The live check holds.** 0 generated candidates at place 1; place 1 identical to Reach v2 on 17 of 17 TIMS Bench
  plant standards and 171 of 171 Enveda natural products; at most 2 per molecule; 0 non-finite scores.
- **Nothing was built for Kaggle.** The branch edits no file that only the integrator edits. The commits after
  `db025b85` change only the records folder.
- **Tests.** The 9 related test files: 105 passed, 0 skipped.

## Blockers and warnings so far

No blocker was found so far. Warnings:

1. The two parts that are not kept (the new feature schema and the merged Stage-1 budget) have no line in
   `pipeline/docs/graveyard.jsonl`, and the second reads `DROP` in `judge.py dirs`.
2. A known candidate whose score is not finite falls back, through `known_pure_sp_plus_f`, to its formula score alone,
   which is a low value. With the tiers on, a generated candidate can then pass it at place 2 or 3; before, this could
   happen only at place 4 or lower. No case was seen in the data. A fix: treat a non-finite known score as one that
   cannot be passed in the tier path.
3. `dev_pubchem_only` falls by 0.0008 with its interval just touching zero, and its Hit@25 with the answer deleted
   falls by 2.6 points. No gate forbids this. The CASMI 2022 PubChem-only stratum (201 molecules) needs a stop rule
   written before the locked read.
4. Thirteen monotone logistic weights end at the 0 bound (Reach v2 had 15). The sign rule allows this.
5. With a library hit below place 3, the tier path keeps the known candidates in their order, while the earlier path
   moves the library hit up. In the development data this made no difference.
6. The thresholds were chosen with models fitted on four folds, while the shipped model is fitted on all five. On
   Kaggle the formula window is 15 ppm plus the 1.45 ppm offset, not 10 ppm. Both are small and shared with Reach v2.

## Checks not reached

- `judge.py dirs` was not run again on the answer-present lists.
- `summary.json` was not checked with `summary_registry.py validate`, and the full test suite was not run.
- The plan for the locked external read was not reviewed to the end. Building the CASMI pools also opens CASMI files,
  and `build_reach_pool.py` refuses CASMI unless it is called with the lock arguments. So every step, not only the
  final script, must go through the lock with the `PASS` record. The stop rule must be written before the read.
- No block for the `PASS` record was written.
