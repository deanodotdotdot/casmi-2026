# The rule of the tree grid on the structure-prior recipe (written and committed before any run or read)

Branch `casmi-diagnostics`, from `main` at 2356374, 4 November 2026. S5's tree setting (max_depth 4, min_child_weight
10) was chosen for 29 features on 3,172 molecules; the structure-prior recipe `merge_rerank_combined3_regroup_top300_poolstruct`
(results/rankers/poolprior/README.md) has 85 features and trains on the 699 GLACIER-clean tier-2 molecules plus their
regrouped copies. This page re-chooses the setting on that recipe.

## The run

`rankers/stack.py --grid --scorers frag2 glacier analogue poolstruct --top 300 --max-rounds 800 --threads 12
--retier-train resample --retier-weight-share 0.20 --keep-ids build/rankers/regroup/dev_glacier_clean.txt
--label combined3_regroup_top300_poolstruct_grid --export --save-oof`: S5's four grid points (max_depth 3 or 4,
min_child_weight 10 or 50) compared by the stack's 5-fold GroupKFold over tier 2's molecules at the 20/40/40 mix on the
plain rows, as `rankers/stack.py` chooses them (`choose`), then the refit of the chosen point on every trained row.
Everything else is the recipe's. The run is one heavy job under the memory watchdog (AGENTS.md).

## The read and the decision

The chosen point's export is paired against `combined3_regroup_top300_poolstruct` on the GLACIER-clean dev molecules
(tier 1 without the final slice, which is never read) with `rankers/scope.py compare --pair
combined3_regroup_top300_poolstruct_grid 300 combined3_regroup_top300_poolstruct 300`, the scope page's amended rule:

**Adopted if** (1) its expected board delta at a tier-B share of 0.2, `0.19 d(class 1, refs >= 1) + 0.28 d(class 2,
would-be A) + 0.2 d(regrouped)`, is positive with its joint-bootstrap 95 % interval above zero, the regrouped term
being the per-molecule mean of the differences on the kept and the resampled tier-1 regrouped tables; and (2)
would-be-A class 2 >= -0.03 and class 1 (refs >= 1) >= -0.03.

If the grid chooses S5's own point (max_depth 4, min_child_weight 10), the refit is the recipe retrained with the same
setting and the read is a replicate, not a candidate: it is reported as such and nothing is registered.

An adopted candidate is registered as `merge_rerank_combined3_regroup_top300_poolstruct_grid` marked NOT A SUBMISSION
CANDIDATE (submissions are the user's decision), then read once on the CASMI 2022 new molecules through
`rankers/casmidiag/read_casmi.py` against S1's and poolstruct's served reads, the read appended to reads.log. An unadopted
export goes to `build/rankers/casmidiag/models/`, never `predict/`. Reported beside the rule, not part of it: the four
grid points' tier-2 out-of-fold readings, the deltas at p2B 0, 0.1, 0.2 and 0.3, tier 2 out of fold on the plain rows and
the regrouped lists.
