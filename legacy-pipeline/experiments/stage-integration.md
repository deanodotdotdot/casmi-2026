# stage-integration

## Hypothesis

Reviewed reusable stages support the champion and accelerate isolated experiments without changing evaluation policy.

## Outcome

Completed items 1–4: reviewed and integrated the stage framework, real champion inference and legacy training
recipes, verified baseline bundles, and reusable molecular computation artifacts. Candidate overrides preserve
the comparison baseline. Review fixes cover contract versions, complete cache outputs, owner/status reporting,
exact legacy feature comparisons, publication identity, and linear-time library visibility membership.

The main checkout holds the verified baseline bundle and 21 reusable stage objects. The cold champion graph
completed 37 stages (21 executed, 16 identical computations reused); its warm run reused all 37. Champion,
evaluation policy, registered models and serving modules are unchanged. This is workflow completion, not promotion.

## Evidence

[Integration verification](../results/stages/integration/verification.json) records the full suite (751 passed,
28 skipped), six follow-up score-adapter tests, full preflight, exact authoritative dev parity and run manifests.
The selected population is 1,619 development molecules. Both real training and molecular artifact evidence are
linked from [the integration record](../results/stages/integration/README.md).

The reproducible full-suite harness is `results/stages/integration/verify.py`. The private initial run and warm
rerun remain under this worktree's `build/lab/champion-pipeline/`. The stable published bundle is resolved by
`results/stages/bundles/published.json`; shared stage artifacts live in the main checkout's `build/lab/stage-store/`.

## Revisit when

Revisit when candidate generation or a new architecture needs an independent predictions-based judge, when
cross-machine numerical equivalence is certified, or when artifact retention/concurrent scheduling is added.
Embedding reuse must retain original numerical batches; historical cache lineage is not inferred from matching keys.
