# swarm-startup

## Hypothesis

Staged launch defaults and a durable shared task registry make agent work reusable, claimable and recoverable across worktrees.

## Outcome

Implemented staged startup with pinned recipes/bundles and inherited shared stage/molecular stores, a durable
worktree-shared task queue, exclusive claims, structured completion receipts and searchable experiment history.
Review covered interrupted launches, claim reassignment, ownership overlaps and completion provenance. The real
champion model smoke executed once and reused the same artifact from a fresh worktree without cache flags.

## Evidence

Implementation commit `2925982678f022712b51fc44e2216b16b4d19b15`.
[Verification and result objects](../results/stages/swarm-startup/README.md).
This assignment predates the registry; its generated legacy config is retained as historical evidence.

## Revisit when

Agents need coordination across independent clones or machines, store locations or recipe interfaces change,
or observed failures require scheduler/retention capabilities beyond the local queue.
