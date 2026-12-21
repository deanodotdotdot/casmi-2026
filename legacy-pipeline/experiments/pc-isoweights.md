# pc-isoweights

## Hypothesis

Up-weighting the tier-2 training lists in which the answer competes with at least five isomers of its own composition
within `s4_rank <= 10` (weight 2.0, else 1.0) makes the trees spend more capacity on the isomer decision and raises
the refs-0 and would-be-A readings.

## Outcome

Null; drop. The premise fails at the count: 588 of 699 tier-2 training molecules are isomer-crowded (84 %), so the
weighting mostly halves the other 111 lists. Quick screen against the base arm: expected board delta +0.0015
[-0.0022, +0.0061], test-like +0.0001 [-0.0086, +0.0090], both inside the random-column control's interval; every
group inside the seed floor. The 52 molecules where the public notebook is first and P is not: +0.0095
[-0.0207, +0.0441], 6 better / 9 worse.

## Evidence

[results/pc/isoweights/README.md](../results/pc/isoweights/README.md), [record.json](../results/pc/isoweights/record.json),
[candidate.md](../results/pc/isoweights/candidate.md); code `rankers/pc_isoweights/`.

## Revisit when

A training population in which isomer-crowded lists are a minority (for example a first stage that resolves formula
less often, or a larger tier 2 with many library-hit lists), or a weighting defined by something other than crowding
(for example by the first stage's isomer confusion on the answer).

## Completion receipt

Recorded by `lab finish` at commit `79b5e3290b39307c9012fe784bf062996d9b6d29` (`experiments/pc-isoweights.result.json`).

- `/home/dean/mass-spec-pc-isoweights/results/pc/isoweights/README.md` — SHA256 `163e42612a32f2dc2dee9b0e01edaf9b82b969165774bd7be1065bbde03c1131`
- `/home/dean/mass-spec-pc-isoweights/results/pc/isoweights/record.json` — SHA256 `7c8836130f1619619d2a8319875f47e5e896045ea5efb08f1258c53885d0bc24`
- `/home/dean/mass-spec-pc-isoweights/results/pc/isoweights/candidate.md` — SHA256 `034c673bf9892143302cde0068c36220b993b1057e93c5445ed5386f0adf19c9`
- `/home/dean/mass-spec-pc-isoweights/experiments/pc-isoweights.md` — SHA256 `8a532cfaffe742c424405f963bb5ae8269085182ebc4ab148faf98b28a26de5a`
