# tierc

State: **completed**, not kept.

## Hypothesis

Adding the multiplex libraries as a tier-C candidate pool raises the hidden test score by placing class-3 conjugate
answers (probe recorded on rankers-tierc: public 0.401 against the champion 0.404).

The candidate is `merge_rerank_combined3_regroup_top300_poolstruct_tierc`: the champion P unchanged, plus 72,256 GNPS
multiplex-library structures in no pool row, added to the 5 ppm window at factor 1.0 (`predict/merge.py` step 4b).

## Outcome

**Public 0.401 against P's 0.404 (-0.003): within the 0.03 noise floor, and the costs-only expectation (-0.0028).**
Tier C is not kept.

- **The class-3 gain did not reach the board.** The benchmark's +0.1202 on the dev set (+0.2555 on the would-be-3 proxy)
  was an upper bound by construction, because the proxy is the multiplex program itself. The board shows no such gain.
- **The costs.** Class 1 -0.0009, would-be A -0.0015, would-be B -0.0147, regrouped -0.0109 and -0.0108, CASMI 2022's new
  molecules -0.0017.
- **What stays on main is tooling only.** The `tier_c` block stays, inert without one. The variant is **not registered**:
  `champion.json` pins `predict/merge_params.json` whole, so `rankers/tierc/register.py` writes it in a private worktree
  only.
- **`lab evaluate` was not run.** The suite reads one set of candidate tables for both sides and has no class 3, so it
  cannot express a change to the retrieval. The readings are the branch's own, listed below.

## Evidence

- **Branch `rankers-tierc`.** The rule `88f701b`, before any read; the dev read `ff06c28`; the CASMI read `1d1b411`; the
  skew check and the code of kernel v17 `25e777a`; the Kaggle record `d11821c`.
- **The integration on `lab/tierc`.** The merge `45603e5`; `33f0e4d` (the variant unregistered, its string stating the
  score); `0ced4b3` (the historical marks).
- **Records.**
  - `results/rankers/tierc/README.md`, with `read.json`, `casmi.json`, `skew.json` (0 of 2,146 differing) and
    `table.json` (tierc.parquet md5 `26433c32eb24fd6fc1210c778a20252d`);
  - `results/benchmark/casmi2022/reads.log`, 2026-11-04T22:30:15Z.
- **Kaggle.**
  - `results/kaggle/v17/`: kernel v17, 7,008 s; `manifest.json` sha256 `4b0074ad…`, `code_manifest.json` `30edd9ae…`;
  - submission 58005366 at 0.401 (`results/kaggle/submissions.csv`; `results/kaggle/README.md`, "The reading of
    4 November 2026"; `tierc_attempts/`).
- **The serving check on the integrated tree** (the champion against main `891f762`; local settings; outputs in the
  assignment's private `build/lab/verify/`):
  - the 40-molecule subset: 40 of 40 lists identical, submissions byte-identical (sha256 `f7749d8f…`);
  - the full placeholder: 400 of 400 identical, byte-identical (`a321f0d7…`), placeholder MRR 1.0 on both.

  The tier-1 skew check was stopped unfinished on the user's instruction.

## Revisit when

- Independent evidence shows that the hidden test's class 3 holds the multiplex program's products, or close conjugates
  of them, at a share the board could see. For example, a class-3 generator or a proxy that is not the program itself
  gains on them.
- Or the board's noise floor falls enough to resolve a gain under 0.01.
