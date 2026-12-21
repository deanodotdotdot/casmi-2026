# pc-swaprule

## Hypothesis

A fixed swap of ranks 1 and 2 of P's list when they are same-composition isomers, the second wins at least three of
four spectral columns (ranker_z, glacier_cos, analogue_ap, frag2_weighted) and the first is more documented (pop),
gains more than it loses.

## Outcome

Negative. Expected board delta −0.0105 [−0.0150, −0.0064] (p2B 0.2, mean regrouped term), test-like −0.0096
[−0.0198, −0.0014], both beyond the reseed floor (0.0013, 0.003). The rule fires mostly where P is right (25 of 32
class2_A swaps demote a correct rank 1; class2_A −0.030); it gains on class2_B (+0.0065, 4 swaps) and on the 52
their-first molecules (+0.019, 3 swaps), where its conditions rarely hold (B wins ≥ 3 spectral votes in 5 of the 23
answer-at-2 lists). Drop.

## Evidence

`results/pc/swaprule/README.md`, `swap.json`, `diagnosis.json`, `candidate.md`; scripts `rankers/pc_swaprule/`.

## Revisit when

A spectral signal separates the answer from a documented same-formula leader at rank 1/2 on the their-first lists
(B winning in a clear majority of those lists while losing where P is right); not for other vote thresholds on these
four columns.

## Completion receipt

Recorded by `lab finish` at commit `34d6bc167231e445bf7477be397abe6b70f49d5b` (`experiments/pc-swaprule.result.json`).

- `/home/dean/mass-spec-pc-swaprule/results/pc/swaprule/README.md` — SHA256 `d8dbdebabc04db01eb910edf9e078fc6a58fa80dcc8c726677964b2350870f45`
- `/home/dean/mass-spec-pc-swaprule/results/pc/swaprule/swap.json` — SHA256 `220886cf40490bd2439d4faa5c751ea4a4271e8a2c3da6e77e5e73a661ffd2ed`
- `/home/dean/mass-spec-pc-swaprule/results/pc/swaprule/diagnosis.json` — SHA256 `6be2609e88df84a5aa312b5b6f7c0ca5748a7159b89bac84991b1d7e3c0549b4`
- `/home/dean/mass-spec-pc-swaprule/results/pc/swaprule/candidate.md` — SHA256 `7a887d882ddecc1b7f28c326f088e257a69d195436fa392b60ad8a5155abbf11`
