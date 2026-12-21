# Adaptive experiment rounds

This workflow applies [POLICY.md](../../POLICY.md) to manager-led experimental rounds. It uses the existing task
queue, worktrees and result receipts. It does not launch agents, add evaluation runs or change the push/submission
gates. A single agent can use the same discovery and reflection templates without creating a lab assignment.

## Retrieve evidence and define the round

Read the previous round's reflection and search related experiments before writing briefs. Use full-text search
for older records, then mechanism/scope filters for annotated records:

```sh
.venv/bin/python lab experiments index
.venv/bin/python lab experiments list --search 'seed'
.venv/bin/python lab experiments list --mechanism seed-averaging --regime quick-screen
.venv/bin/python lab experiments list --prerequisite more-training-lists
```

Read the linked result objects and the revisit conditions. A null on one population or fitting regime is not a
universal rejection of a mechanism. State what changed before repeating it. Tags are retrieval aids, not proof
that two readings are comparable. [Task queue documentation](task-queue.md#structured-learning) describes the fields.

Copy the [round template](../agents/templates/round.md) to `results/rounds/NAME.md` (create the directory if needed).
Record the question, pinned baseline, relevant prior work, roles, owned paths and information dependencies. This
is a working plan during the round; complete its reflection and commit it with the round's evidence afterward.
Keep experiment notes in their existing four-part format. Subsequent rounds link the completed record rather than
rewriting it.

Design roles around the information needed. For example, a diagnostic investigator can locate a ranking failure,
a training-data investigator can establish which molecules support a clean comparison, and an implementer can
test the resulting candidate. These are examples, not standing roles or a required team size. Independent
diagnoses may run in parallel; a dependent candidate starts after its diagnosis is available. The manager retains
shared-interface and integration work. Use the existing launcher and disjoint CPU shares for concurrent agents.

## Discover, then choose one candidate

When the mechanism is unclear, use the [discovery brief](../agents/templates/discovery.md). State the failure to
explain, prior evidence, permitted diagnostics, a time/effort boundary, the deliverable, and who selects the
candidate. Leave implementation choices open within that scope. Discovery can finish with a useful diagnosis,
null, or prerequisite instead of a candidate.

When a candidate is ready, fill the [candidate decision](../agents/templates/candidate.md) before its first
comparative dev read. Save it under the assignment's owned results directory, for example
`results/NAME/candidate.md`, and include it with `lab finish --evidence`. Record the baseline, population, fitting
procedure, fixed settings, evidence wanted and conditional fallback. Commit the decision before reading where
practical; at minimum preserve the dated decision before execution. Never revise it afterward to describe a
different tested candidate.

The manager can select the candidate after a discovery-only assignment, or explicitly delegate that selection
within a bounded assignment covering both phases. Delegation allows the worker to record the choice and continue
without another confirmation. A separate follow-up assignment is needed if the diagnosis changes pinned scope,
baseline or ownership. Existing `--stage` entries describe scope; they do not schedule these phases. For a known
candidate, use the candidate decision directly and skip discovery.

Candidate selection can use permitted dev diagnostics, but the resulting read is adaptive development evidence.
It is not independent confirmation. Keep final-slice and other held-out data out of this loop, following POLICY.md.
Every comparative reading still uses one candidate and a fallback only when its recorded condition occurs.

## Preserve findings and reflect

Keep optional structured learning in `experiments/NAME.learning.json`, beside the four-part experiment note. Start
from the [empty template](../agents/templates/learning.json). Include that path in the assignment's owned paths
if the worker will write it. `--learning FILE` on `tasks add` or direct `lab new` pins initial context and creates
this file in the worktree; it can be refined before completion to describe what was actually studied.

`lab finish` validates and snapshots this file into the completion receipt. Commit the sidecar with the note and
receipt so another clone can index its tags. The free-text revisit condition explains the prerequisite tags.
Record the useful finding even when the candidate is null; for example, a seed-averaging experiment may also
establish the variability of the measurement. Related references and `changes` explain how it builds on earlier work.

After reviewing the actual results, complete the round's reflection:

1. Observations with links: what was learned and what remained unresolved.
2. A suspected bottleneck, distinguishing evidence from interpretation.
3. What to keep or change in roles, prompts, information flow or problem formulation, and why.
4. The evidence the next assignment should return, or the prerequisite for resuming the line of work.

Assess scientific outcomes and the process separately. A valid null or a decision to stop can be productive.
Do not infer that every plateau is a team failure or manufacture a new role after every round. The next manager
starts from this record; there is no automatic requeue, submission, or change of champion.

The role adaptation, reflection loop and discovery separation are inspired by
[EAT's supervisor](https://github.com/caoshiyi/EAT/blob/main/agent_team/SUPERVISOR.md) and
[phased team launcher](https://github.com/caoshiyi/EAT/blob/main/agent_team/launch_team.sh), adapted to this
repository's scientific protocols and existing lab lifecycle.
