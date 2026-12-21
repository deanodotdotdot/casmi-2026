# pc-noorder

## Hypothesis

Without s4_rank and order_score the trees weigh documentation through its own columns against the spectral evidence,
and the refs-0 readings rise.

## Outcome

A small loss. Quick screen with `--drop s4_rank order_score` against the base arm on the 609 GLACIER-clean dev
molecules: expected board delta -0.0038 [-0.0079, +0.0003] (random-column control +0.0021 [-0.0007, +0.0052], seed
floor 0.0013), test-like -0.0072 [-0.0224, +0.0068] (inside the control); class2_A -0.016 [-0.029, -0.004], 17 / 40;
refs-0 class-2 subsets -0.03 (within the 0.032 refs-0 floor), none rose. The trees moved the order's 0.57 gain share
to `ranker_score` (0.32), the analogue columns and `pop_pmid`; the 52 notebook-first molecules gained 2 first places,
the 123 we win lost 3, and the 328 both win lost 9. Few-peak lists lost more. Drop.

## Evidence

`results/pc/noorder/` (README.md, screen.json, fit.json, movement.json, candidate.md); script
`rankers/pc_noorder/analyze.py`.

## Revisit when

The first-stage order changes (a different prior weight than 0.15 or a different ranker), or a column exposes the
documentation prior per isomer group so that the trees could separate it from the spectral score in a way they
cannot rebuild from `ranker_score` and `pop`.

## Completion receipt

Recorded by `lab finish` at commit `127e00f52380016372c4e6530aba949e2e858e36` (`experiments/pc-noorder.result.json`).

- `/home/dean/mass-spec-pc-noorder/results/pc/noorder/README.md` — SHA256 `bc984253590d0c499e238c642b57b956dbd0affa44a50d2dd20295518cb76368`
- `/home/dean/mass-spec-pc-noorder/results/pc/noorder/screen.json` — SHA256 `ef1c188d7fd0e0eb2099524bf04df3c033cdaeaf1dc5bcaafed23c22ef7b4a4e`
- `/home/dean/mass-spec-pc-noorder/results/pc/noorder/movement.json` — SHA256 `d1867c116534f15a2faa0c1002a95d10411769bc4bc9c45007bf0a0ec4ab6cca`
- `/home/dean/mass-spec-pc-noorder/results/pc/noorder/candidate.md` — SHA256 `adf1c7d169c5df0745562094d09f89f82fa3da36728aba7cc3802d43bc6400a8`
- `/home/dean/mass-spec-pc-noorder/experiments/pc-noorder.md` — SHA256 `8a7d0c2d55fe7f43e16d51fa3fa95b63296d15467e12e14c3a34773d8f945196`
