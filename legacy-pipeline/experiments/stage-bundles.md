# stage-bundles

## Hypothesis

A verified immutable baseline bundle and compact overrides let agents reuse the actual champion artifacts without
repeating feature generation or silently relabeling legacy tables.

## Outcome

Published a usable local bundle with pinned dev/training candidates, feature blocks, champion model, policy cohorts,
benchmark condition/twin visibility and source-fold artifacts. Legacy imports reject changed source bytes, candidate
scope/order/base values, missing/duplicate rows and tiny numerical changes. Poolstruct's derivation is reproduced
exactly from its historically MD5-bound source. Other legacy pairings remain explicitly reviewed current snapshots;
historical execution and fitted-model training hygiene are not independently proven.

Cold/warm runs and one-stage overrides passed. The champion agent consumed the same assets from its own worktree and
completed its development graph. The final bundle and that consumer's earlier bundle have identical asset records.

## Evidence

Implementation: `3ce8416`, `8dd116c`, `d695303`, `5f6da7a` and this evidence commit.
[Publication](../results/stages/bundles/publication.json),
[local pointer](../results/stages/bundles/published.json),
[reuse](../results/stages/bundles/reuse.json),
[cross-worktree consumption](../results/stages/bundles/cross-worktree.json), and
[replay script](../results/stages/bundles/reuse_check.py).
Startup doctor completed code checks with the known serving-revision warning; `lab check` passed.
The combined stage/bundle test run passed. No final-slice scores, uploads, submission or champion policy changes.

## Revisit when

A source pin changes, a new provenance-backed feature lineage becomes available, a training population changes,
or a consumer needs the absent tier2 kept top300 files. Reproduce or review that lineage explicitly; do not refresh
pins merely to bypass a mismatch. New experiment parameters may replace the corresponding stage through the resolver.
