# Staged startup and durable queue verification

Implementation: `2925982678f022712b51fc44e2216b16b4d19b15`. This is infrastructure evidence, not a model comparison
or promotion. No training, final-slice reads or submissions were performed.

[Store smoke](store-smoke.json) records two fresh worktrees created by the new CLI: one from a claimed queue task,
one directly. Both inherited the primary checkout's stage/molecular stores and pinned the same champion bundle.
The first ran the real champion recipe's `model` target; the second reused its exact stage key without input/store
flags. Both closed through `lab finish`, committed their receipts on their own branches, and remained searchable
by outcome. The queued task reached `completed`.

[Test results](tests.json) come from the existing integration verifier, which supplies shared fixture data read-only:

```sh
/Users/dean/dev/mass-spec/.venv/bin/python results/stages/integration/verify.py \
  --input-root /Users/dean/dev/mass-spec --output build/lab/swarm-startup/final-tests.json
```

The startup/queue tests include concurrent claims in separate processes, stale-token rejection, release during a
producer, interrupted worktree/branch recovery, conflicting completion receipts, dirty-source fingerprints,
cross-worktree artifact reuse, and history retained after worktree removal. They also check bundle pins and exact
authorization of a molecular store under the shared input root. [Contract checks](contracts.json) passed.
[Code-only doctor](doctor.json) was ready with the existing serving-code drift warning; no champion hashes changed.

The queue is local to this clone's Git common directory. These tests do not certify a distributed scheduler,
cross-host cache reuse, artifact retention or automatic scientific acceptance. Workflow: [task queue and history](../../../docs/workflows/task-queue.md).
