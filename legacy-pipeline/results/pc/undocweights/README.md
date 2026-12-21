# pc-undocweights: train harder where the answer is the less documented isomer (7 November 2026)

**Question.** The public notebook beats P on undocumented answers that a more documented same-formula isomer outranks
in our list. Does up-weighting the tier-2 training lists where that happens teach the trees to withhold the
documentation prior, and raise the refs-0 readings?

**Method.** One quick screen (`rankers/quickscreen.py`, base revision f682b18). Weights
(`rankers/pc_undocweights/weights.py`): 3.0 for a tier-2 training molecule whose class2 ordinary list holds, at
`s4_rank <= 25`, a same-`composition` non-answer with `pop` strictly above the answer's; 1.0 otherwise (`is_answer`
read on tier 2 only, for the weight). Candidate fitted with `--molecule-weights` at the base arm's 720 rounds, seed 0,
8 threads; read against the base arm (`/home/dean/mass-spec/build/quickscreen/base`) on the 609 GLACIER-clean dev
molecules, bootstrap over molecules (2,000, seed 0). Movement on the public comparison sets:
`rankers/pc_undocweights/movers.py`. Every number below is in [record.json](record.json) (and
[screen.json](screen.json), [counts.json](counts.json), [movers.json](movers.json), [fit.json](fit.json)).

**Counts (before fitting).** 699 training molecules; **394 at 3.0, 305 at 1.0** (the weighted set holds 79.5 % of the
molecule weight; 23 lists without the answer stay at 1.0). Answer pop among the weighted: 92 at pop 0, median 1.61 on
the tables' pop scale (unweighted: 23 at pop 0, median 9.62). The rule is not a narrow up-weighting: more than half
of the tier-2 lists have a more documented isomer of the answer in the top 25, so the weight in effect down-weights
the 305 lists where the answer is the best documented of its composition.

**Readings (candidate minus base, MRR, 95 % interval, better / worse).**

| group | n | delta | better / worse |
|---|---|---|---|
| class1_refs | 485 | +0.0017 [−0.0050, +0.0085] | 17 / 20 |
| class2_A | 379 | **−0.0146 [−0.0255, −0.0043]** | 13 / 35 |
| class2_B | 230 | +0.0001 [−0.0168, +0.0165] | 18 / 16 |
| regrouped_kept | 230 | −0.0132 [−0.0284, +0.0011] | 13 / 30 |
| regrouped_resampled | 230 | −0.0101 [−0.0260, +0.0043] | 15 / 25 |
| class2_A refs 0 | 51 | **−0.0445 [−0.0851, −0.0123]** | 3 / 9 |
| class2_B refs 0 | 78 | −0.0088 [−0.0392, +0.0170] | 8 / 5 |
| regrouped_kept refs 0 | 78 | −0.0079 [−0.0269, +0.0099] | 3 / 10 |
| regrouped_resampled refs 0 | 78 | −0.0093 [−0.0245, −0.0004] | 3 / 6 |

- **Expected board delta** (p2B 0.16 lies between): p2B 0.1 −0.0049 [−0.0086, −0.0010], p2B 0.2 −0.0061
  [−0.0102, −0.0014]. Random-column control (`null_random_r720`): p2B 0.1 +0.0022 [−0.0008, +0.0056]. Seed floor 0.0013.
- **Test-like board delta: −0.0135 [−0.0247, −0.0039]**; control +0.0029 [−0.0074, +0.0136]; seed floor 0.003.
- Both board deltas lie below the control's interval and beyond the seed floor four times over: **a loss, not a null.**
  class2_A loses 0.015 (inside the 0.017 seed floor for a single group, but 35 worse against 13 better), and its refs-0
  subset loses 0.045 (beyond the 0.032 refs-0 floor). Everything here is well below the public board's 0.03 noise floor.
- **The public comparison sets** (class-2 reading by would-be group): the 52 where the notebook is first and P is not,
  +0.0068 [−0.046, +0.061], 12 better / 12 worse, top-1 2 → 4 (refs 0: n 9, 3 / 3); the 123 where P is first and it is
  not, −0.0081 [−0.035, +0.019], 4 better / 7 worse, top-1 110 → 109. Nothing moved beyond noise on the target set.
- **Mechanism check** (gain share, base → candidate): `s4_rank` 0.514 → 0.457, `analogue_rank` 0.081 → 0.115,
  `pop_pmid` 0.052 → 0.061, `pop` 0.011 → 0.013. The weighted trees lean *more* on documentation, not less: the
  reweighting did not teach them to withhold the prior.

**Limits.** One seed, one weight, quick-screen fit (not the champion's procedure). The weighting acts on all of a
molecule's queries (ordinary and regrouped), as `--molecule-weights` does. The comparison sets' "P" labels come from
kernel v16; the base arm here is a tier-2-only refit of the champion's recipe, close to but not P (base top-1 on the
52 is 2 of 52). Their notebook's lists were not re-read.

**Recommendation: drop.** Up-weighting by "a more documented isomer sits near the top" costs the class-2 A and refs-0
readings and does not move the notebook-first molecules. Training weight is not the lever for the prior's
over-reach; the lists that would teach it are, by this rule, the majority already.
