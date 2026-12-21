# pc-popgroup

## Hypothesis

Documentation columns relative to the candidate's same-composition group in the list (group size, documented count,
max pop, pop minus max, rank, share) let the trees spend the prior where it separates isomers and withhold it where
the whole group is undocumented, raising the refs-0 and would-be-A readings without a cost elsewhere.

## Outcome

Dropped. Quick screen (720 rounds, seed 0, 8 threads) against the base arm on the 609 GLACIER-clean dev molecules:
expected board delta +0.0008 [-0.0023, +0.0038] (null; control +0.0022); test-like board delta -0.0087
[-0.0185, -0.0009] (control +0.0029 [-0.0074, +0.0136]), every refs-0 subset negative (class2_A refs 0 -0.028).
The six columns took 0.95 % of the gain. On the 52 molecules where the public notebook is first and P is not:
-0.022 [-0.062, +0.013] (control -0.006).

## Evidence

`results/pc/popgroup/` (README.md, record.json, screen.json/md, fit.json, movement.json, candidate.md);
`rankers/pc_popgroup/blocks.py`, `rankers/pc_popgroup/movement.py`.

## Revisit when

A column that separates same-formula isomers by fragment evidence exists and the prior's withdrawal can be
conditioned on it; group-relative documentation alone did not help.

## Completion receipt

Recorded by `lab finish` at commit `b37d8a24db6835b53738ee7710f5ef3a53e05c26` (`experiments/pc-popgroup.result.json`).

- `/home/dean/mass-spec-pc-popgroup/results/pc/popgroup/README.md` — SHA256 `366c3205dd5d95eb21a21e339cdfa48194198d9e38392031b16b08109e463e09`
- `/home/dean/mass-spec-pc-popgroup/results/pc/popgroup/record.json` — SHA256 `62e26544b367ee385b378cf5dd304b2ce901ca41dcbc369d0888f961a7ef155b`
- `/home/dean/mass-spec-pc-popgroup/results/pc/popgroup/candidate.md` — SHA256 `6b1e617496f87235fcefc0ff2719fe1e037715e79720cb15873bf2b18e10a6b8`
- `/home/dean/mass-spec-pc-popgroup/results/pc/popgroup/movement.json` — SHA256 `384a3ebf09aa0169fe06e9de24db1bbc7c5f744e7454b39def1d2cb8a7e6386d`
- `/home/dean/mass-spec-pc-popgroup/results/pc/popgroup/screen.json` — SHA256 `c48f82679aee7bc50a20e48efcf880a527b69979d1347990cebc7a2faa9c2222`
