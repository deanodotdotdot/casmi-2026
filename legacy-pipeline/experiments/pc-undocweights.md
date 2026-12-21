# pc-undocweights

## Hypothesis

Up-weighting tier-2 lists whose answer is the less documented isomer (a same-composition non-answer with higher pop at
s4_rank <= 25 in the class2 ordinary list; weight 3.0, else 1.0) teaches the trees to withhold the documentation prior
when the spectral evidence contradicts it, raising the refs-0 readings.

## Outcome

Loss (drop). 394 of 699 training molecules qualified (79.5 % of the molecule weight), so the rule is broad. Quick
screen against the base arm: expected board delta −0.0049 [−0.0086, −0.0010] (p2B 0.1), test-like −0.0135
[−0.0247, −0.0039], both below the random-column control's interval; class2_A −0.0146 (13 / 35), class2_A refs 0
−0.0445 [−0.085, −0.012]. The 52 notebook-first molecules +0.007 [−0.046, +0.061] (12 / 12). The trees' gain on
pop_pmid rose (0.052 → 0.061): no withholding of the prior was learned.

## Evidence

`results/pc/undocweights/` (README.md, record.json, screen.json, counts.json, movers.json, fit.json, candidate.md);
code `rankers/pc_undocweights/`. One seed, quick-screen fit.

## Revisit when

A narrower rule (e.g. pop-0 answers only, or lists where the rival is first and the spectrum favours the answer)
is wanted, or a feature lets the trees see when spectral evidence contradicts documentation; reweighting alone did not.

## Completion receipt

Recorded by `lab finish` at commit `642a446f504426fd86e71485d3e92f4dff1dc678` (`experiments/pc-undocweights.result.json`).

- `/home/dean/mass-spec-pc-undocweights/results/pc/undocweights/README.md` — SHA256 `a50677280054d5cefad749a1252bf7fd3bcbd202dde31b01cb1769e5244a5646`
- `/home/dean/mass-spec-pc-undocweights/results/pc/undocweights/record.json` — SHA256 `f92ad6650618be62bc31cb53b81c0a1ccc4593f7deaf7ed0df12a4e7247aecc5`
- `/home/dean/mass-spec-pc-undocweights/results/pc/undocweights/candidate.md` — SHA256 `671f4dc619006fdd4bb4a05cc44bef24c1e512fe75cd825098dee160b8a53fbf`
- `/home/dean/mass-spec-pc-undocweights/experiments/pc-undocweights.md` — SHA256 `60d7e3890a7da75c083b0e6223b4cf17cdfcd1e5e2c9bfa5b98c998835474c45`
