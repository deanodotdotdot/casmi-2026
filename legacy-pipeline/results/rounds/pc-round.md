# Round: pc (the public-comparison round, 7 November 2026)

## Question and starting point

- Question this round should answer: which of the patterns in the molecule-by-molecule comparison of the public 0.482
  notebook's lists with ours (`results/public_compare/README.md`) can be turned into a gain on the dev groups, with
  the same-formula isomer flips, the documentation prior's double role, thin spectra, spectrum agreement and the
  +2 ppm precursor bias each tested once?
- Base revision: the commit of this record on `main` (after the merges of `lab/gap-public` and `lab/window`).
  Baseline and regime: the quick screen's base arm (`build/quickscreen/base`, the v16 recipe on tier 2) for column
  and weighting arms; gap-crossfit2's fold readings for the one cross-fit; P's record (`ac5658eb…`) for the rule and
  the discovery. Champion: kernel v20 (0.420), unchanged by any reading here.
- Previous round and relevant experiment records: `results/gap/README.md`, `results/gap2/README.md`,
  `results/rankers/window/README.md` (three nulls on the precursor mass), `results/gap/public/README.md`.
- What changed since related experiments: the first direct look at what a 0.48 pipeline does differently on molecules
  we understand (the 52 their-first and 123 ours-first lists), and the instrument finding on the precursor mass.

## Roles and information flow

Ten experimenters (Opus 5.5 agents), each in its own `lab new` worktree, 3 CPUs each, five at a time on CPUs 15 to 29
(another manager's round holds 0 to 14). Common brief: `docs/handoff/briefs/pc_round_common_brief.md`; each worktree's
`build/lab/task.md` holds it with the experiment's section.

| Role / assignment | Information needed or deliverable | Owned paths | Depends on | Discovery boundary / candidate selector |
|---|---|---|---|---|
| pc-popgroup | documentation relative to the same-formula group: six columns, quick screen | `rankers/pc_popgroup/`, `results/pc/popgroup/`, `experiments/pc-popgroup.*` | none | manager-fixed candidate |
| pc-formula | formula-group aggregate columns, quick screen | `rankers/pc_formula/`, `results/pc/formula/`, `experiments/pc-formula.*` | none | manager-fixed candidate |
| pc-evidence | query evidence-strength columns, quick screen | `rankers/pc_evidence/`, `results/pc/evidence/`, `experiments/pc-evidence.*` | none | manager-fixed candidate |
| pc-calrefit | the precursor calibration with refitted trees, cross-fit (the round's only cross-fit) | `rankers/pc_calrefit/`, `results/pc/calrefit/`, `experiments/pc-calrefit.*` | `results/rankers/wcal` tables on the remote | manager-fixed candidate |
| pc-anatomy | discovery on the 52 / 123 lists: what the columns say, where their first guesses sit in our space; one proposed candidate | `rankers/pc_anatomy/`, `results/pc/anatomy/`, `experiments/pc-anatomy.*` | none | manager selects from the proposal |
| pc-noorder | the trees without `s4_rank` and `order_score`, quick screen | `rankers/pc_noorder/`, `results/pc/noorder/`, `experiments/pc-noorder.*` | none | manager-fixed candidate |
| pc-isoweights | isomer-crowded tier-2 lists weighted 2.0, quick screen | `rankers/pc_isoweights/`, `results/pc/isoweights/`, `experiments/pc-isoweights.*` | none | manager-fixed candidate |
| pc-undocweights | lists whose answer is the less documented isomer weighted 3.0, quick screen | `rankers/pc_undocweights/`, `results/pc/undocweights/`, `experiments/pc-undocweights.*` | none | manager-fixed candidate |
| pc-swaprule | a fixed isomer swap at rank 1 on P's lists, no fit | `rankers/pc_swaprule/`, `results/pc/swaprule/`, `experiments/pc-swaprule.*` | none | manager-fixed candidate |
| pc-votes | per-spectrum agreement columns, quick screen (fallback: tier A only) | `rankers/pc_votes/`, `results/pc/votes/`, `experiments/pc-votes.*` | none | manager-fixed candidate |

Wave 1: pc-anatomy, pc-calrefit, pc-popgroup, pc-formula, pc-evidence. Wave 2 (started by a launcher when wave 1 has
finished): pc-noorder, pc-isoweights, pc-undocweights, pc-swaprule, pc-votes. Pinned numerics: 8 XGBoost threads,
720 rounds, seed 0, bootstrap 2,000 resamples seed 0, in every arm.

## Reflection after the round (written 7 November 2026, 17:30 CET)

All ten finished between 16:25 and 17:07 CET (8 to 30 minutes each), every branch within its owned paths, merged
into `main` without conflict. Readings are candidate minus base on the 609 GLACIER-clean dev molecules, paired, with the
random-column control at the same rounds beside them (`build/quickscreen/null_random_r720`: expected board +0.0021
[−0.0007, +0.0052], test-like +0.0029 [−0.0074, +0.0136]); the reseed floor is 0.0013 (expected) and 0.003 (test-like).

| experiment | expected board delta | test-like board delta | verdict | record |
|---|---|---|---|---|
| pc-popgroup | +0.0008 [−0.0023, +0.0038] | −0.0087 [−0.0185, −0.0009] | null, adverse on refs 0 | [popgroup](../pc/popgroup/README.md) |
| pc-formula | +0.0008 [−0.0023, +0.0040] | −0.0011 [−0.0116, +0.0088] | null: the base already has the answer's formula first in 94 to 99 % of lists | [formula](../pc/formula/README.md) |
| pc-evidence | −0.0011 [−0.0053, +0.0028] | −0.0038 [−0.0158, +0.0078] | null | [evidence](../pc/evidence/README.md) |
| pc-noorder | −0.0038 [−0.0079, +0.0003] | −0.0072 [−0.0224, +0.0068] | small loss: the fixed 0.15 mix in S4 is worth about +0.004 | [noorder](../pc/noorder/README.md) |
| pc-isoweights | +0.0015 [−0.0022, +0.0061] | +0.0001 [−0.0086, +0.0090] | null: 84 % of tier-2 lists are isomer-crowded, so the weight cannot redirect capacity | [isoweights](../pc/isoweights/README.md) |
| pc-undocweights | −0.0049 [−0.0086, −0.0010] | −0.0135 [−0.0247, −0.0039] | loss; the trees lean more on documentation, not less | [undocweights](../pc/undocweights/README.md) |
| pc-swaprule | −0.0105 [−0.0150, −0.0064] | −0.0096 [−0.0198, −0.0014] | loss: 25 of 32 class-2 swaps demote a correct rank 1 | [swaprule](../pc/swaprule/README.md) |
| pc-votes | −0.0014 [−0.0042, +0.0016] | −0.0063 [−0.0201, +0.0061] | null; agreement adds nothing beyond ranker max, min and mean | [votes](../pc/votes/README.md) |
| pc-calrefit (cross-fit, against gap-crossfit2) | partial (class 1 + A) −0.0016 [−0.0050, +0.0021] | would-be A −0.003, B +0.020 [−0.001, +0.039] | null on the test range; the B gain is the dev set's tail beyond 5 ppm | [calrefit](../pc/calrefit/README.md) |
| pc-anatomy (discovery) | | | no candidate | [anatomy](../pc/anatomy/README.md), [candidate](../pc/anatomy/candidate.md) |

| Observation and evidence link | Suspected bottleneck and uncertainty | Keep/change in roles, prompts or workflow | Evidence wanted next |
|---|---|---|---|
| On the 52 lists the notebook wins, our fragment family favours the answer (0.70 against 0.26) while the analogue columns, the raw per-spectrum cosines and GLACIER favour P's leader; on the 123 we win the families reverse ([anatomy](../pc/anatomy/README.md), section 1). | The notebook's picks track fragment evidence and ours spectral similarity; leaning either way trades one set against the other (about 33 of 47 won against 57 of 98 lost), which is why fusion reads below P. Shares on 47 to 98 lists, intervals ±0.13. | The discovery assignment was the most informative of the ten; the nine fixed candidates were each a null or a loss. Keep the discovery-first shape for the next round and spend fewer agents on fixed guesses. | A serving-time signal that tells the two kinds of list apart before the answer is known; none of the query properties tried here (peaks, agreement) does. |
| Documentation is not what loses the 52: the leader is more documented in 15, less in 13, both undocumented in 19 ([anatomy](../pc/anatomy/README.md)); relative documentation, undocumented-answer weights and the rank-1 swap all read null or negative. | The comparison's reading of the 52 as "undocumented answers beaten by documented isomers" was about half the lists; the prior's role was overstated. | Correct the comparison record ([erratum](../public_compare/README.md)). | None on the prior. |
| The formula decision is already made: the base arm has the answer's composition first in 94 to 99 % of lists ([formula](../pc/formula/README.md)); the within-formula order is the loss, as every round since the first gap round has found. | Same-formula isomers are separated by none of the 92 columns in a way the trees do not already use. | Stop proposing columns derived from the first-stage columns or from documentation. | Isomer-separating spectral evidence fitted to timsTOF (the larger lever named in `results/gap/README.md`), or a fragment-level scorer that reads the 52 and the 123 the same way. |
| The calibration cannot pay through an unsigned mass error (its gain share falls when calibrated; [calrefit](../pc/calrefit/README.md)). | The trees use `mass_error_ppm` for the window edge, not the bias. | Close the precursor-mass line: three table-level arms and one refit, all null on the test range. | Only a signed mass-error column from the calibrated precursor, if the line is ever reopened. |
| The public_compare count "their first guess is outside our 300 for 95 molecules" was a key mismatch; by metric key it is 43, and 566 of their 609 first guesses are in P's 300 ([anatomy](../pc/anatomy/README.md), section 3). | Scope is not the difference between the two pipelines. | Erratum recorded. | None. |

- Scientific findings, including useful nulls and scope limits: ten readings, no candidate; the round closes the
  documentation-prior, first-stage-order, query-evidence, spectrum-agreement, training-weight, rank-1-rule and
  precursor-calibration lines on the dev groups (each one seed, the quick screen or one cross-fit; the champion's full
  procedure was not run for any). The one new fact is the anatomy's split: fragment evidence against spectral
  similarity, in both directions.
- Process finding: fixed single candidates on patterns read from 52 and 123 lists are cheap (8 to 30 minutes each) and
  mostly null; the discovery assignment returned the information. The launcher's slot replacement worked; stopping a
  session after DONE is what makes the panes disappear.
- Next decision: stop this line. The next round should start from the anatomy's split and from the larger levers
  (isomer-level spectral evidence fitted to timsTOF; the contrastive ranker retrained without the benchmark hold-out),
  each the user's decision because they need a GPU.
- Rationale and next assignment(s), if any: none assigned by this round.
