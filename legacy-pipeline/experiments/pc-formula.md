# pc-formula

## Hypothesis

Formula-group aggregate columns (eight per row, over the rows of the candidate's composition within its list, from
first-stage columns) let the trees separate the formula decision from the isomer decision and raise would-be A and
class 1 where the leader has the wrong composition.

## Outcome

Null; dropped. Quick screen against the shared base arm (seed 0, 8 threads, 720 rounds): gain share 0.0038; expected
board delta +0.0008 [−0.0023, +0.0040] (random control +0.0021), test-like −0.0011 [−0.0116, +0.0088] (control
+0.0029); every group inside the seed floor. The base arm's first guess already has the answer's composition in 94 to
99 % of lists, and the candidate changes that in at most two lists per group; on the 14 molecules whose P leader has
the wrong composition it is, if anything, worse.

## Evidence

`results/pc/formula/README.md`, `record.json` (with `screen.json`, `fit.json`, `analysis.json`), `candidate.md`;
code `rankers/pc_formula/blocks.py`, `analyze.py`.

## Revisit when

A first-stage change makes wrong-formula leaders common (above about 10 % of lists), or a formula signal that is not
a function of the existing first-stage columns (for example a new fragment-tree formula score) is available.

## Completion receipt

Recorded by `lab finish` at commit `bf10523196caa7da00f521886d3051c38f6b7263` (`experiments/pc-formula.result.json`).

- `/home/dean/mass-spec-pc-formula/results/pc/formula/README.md` — SHA256 `78ae8f15299ff6f5d5e238a9cb0df325eb584b17c0ddceb41658f562a9bf951a`
- `/home/dean/mass-spec-pc-formula/results/pc/formula/record.json` — SHA256 `813459001ec17243c673c711b404734488d0ef49e7b653ae809773e492fb913e`
- `/home/dean/mass-spec-pc-formula/results/pc/formula/candidate.md` — SHA256 `0a46420bcae817e6b73c210d26d306d3b6c6dec54f08b851bcb26e52105da412`
- `/home/dean/mass-spec-pc-formula/results/pc/formula/screen.json` — SHA256 `a258dd7d25915609a3eb60a6d6a560d973d922972e31f62030ec131b4702cad2`
- `/home/dean/mass-spec-pc-formula/results/pc/formula/fit.json` — SHA256 `c3ec30b5e522b5d27d00fb869d5c7338316d80b22ea8659c03b4e1f5639978a1`
- `/home/dean/mass-spec-pc-formula/results/pc/formula/analysis.json` — SHA256 `94da728cad1b88bb22c86693c50a9f6f2409e0a05f7e67e4ebec9bb5408d3e83`
- `/home/dean/mass-spec-pc-formula/experiments/pc-formula.md` — SHA256 `b87e5190e2a18f388793ffc16be428786e9f3f51a6959741fcca3658f259751e`
