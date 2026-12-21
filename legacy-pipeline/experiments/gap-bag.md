# gap-bag

## Hypothesis

Averaging five seeds of the champion recipe reduces the trees variance and reads at or above the single fit on every dev group; a reseed alone moves a group by about 0.01.

## Outcome

Noise floor measured; the bag is not worth adopting (6 November 2026; quick screen, 720 rounds, 8 threads, base
`b6c837e`). A reseed alone (seeds 1 to 4 against the base arm's seed 0) moves a dev group by up to 0.017 (class2_B;
the other four at most 0.009), a refs-0 subset by up to 0.032 (class2_B, n 78; the others at most 0.016), the
expected board delta by at most 0.0013 and the test-like board delta by at most 0.0029; 4 of the 44 reseed rows have
a molecule-bootstrap interval that excludes zero. The five-seed bag against seed 0: expected board +0.0022
[-0.0006, +0.0053], test-like board -0.0035 [-0.0141, +0.0061]; no group outside one reseed's range, class2_B
(-0.0048) and regrouped_kept (-0.0013) below the single fit, class2_A refs-0 -0.0140 [-0.0505, +0.0197]. Against the
mean of the five single fits it is ahead on all five groups (+0.0007 to +0.0058) and behind on the class2 refs-0
subsets. Scoring the dev rows takes 67.7 s against 10.4 s (6.5 times). Recommendation: drop the bag; read this
round's screens against the floor (about 0.02 per group, 0.03 per refs-0 subset), on the two board deltas first.

## Evidence

- [results/gap/bag/README.md](../results/gap/bag/README.md), records [summary.json](../results/gap/bag/summary.json)
  and [serve_time.json](../results/gap/bag/serve_time.json), the five screens in `results/gap/bag/screens/`.
- Scripts: `rankers/gap_bag/` (`run_fits.sh`, `run_reads.sh`, `summarize.py`, `serve_time.py`).

## Revisit when

A candidate's claimed gain is smaller than the seed floor and a steadier instrument is needed (test a bag-against-bag
screen then), or the trees are refitted on several times more molecules, where the seed's share of the variance and
the bag's value would both change.

## Completion receipt

Recorded by `lab finish` at commit `b29b251b5088b40554d1325d9fc4181594cc5211` (`experiments/gap-bag.result.json`).

- `/home/dean/mass-spec-gap-bag/results/gap/bag/README.md` — SHA256 `fce54773307cfbb8e0ba7f1ac830c611dd1856948807b19b63c93316f5501622`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/summary.json` — SHA256 `25d5849d8ed4294c7a558ebd978a6983da1f96a119502a69527a50d8e28b3699`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/serve_time.json` — SHA256 `a0d21d79458cfe37986cf372840defe6c8a125ffb2c979fd49e4cab461ae56cd`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/screens/bag5/screen.json` — SHA256 `73eb4160f82833b006fce7ffe5ca70a7acb46134b8a582a57357bbb46a975fd3`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/screens/seed1/screen.json` — SHA256 `127d3e0705f138c6a1592d6a1ba370e53e15191f3c96ac42212ea9b2907cddda`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/screens/seed2/screen.json` — SHA256 `dcd918daa86a2c51ecfe1f5664a499f09994af46604ea7a2f5857c8bd984ee87`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/screens/seed3/screen.json` — SHA256 `fd317399098d548d86c1f150a613f5acd917f712d01dc8a1c527d7d21589e457`
- `/home/dean/mass-spec-gap-bag/results/gap/bag/screens/seed4/screen.json` — SHA256 `c6c88aa25f5a04b95b925d84e848b9a96fe203ef6352bb2e7702cae2de1c0a39`
