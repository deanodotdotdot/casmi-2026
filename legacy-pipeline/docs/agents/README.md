# Agent startup

These procedures apply [the single repository policy](../../POLICY.md) to sessions that run several agents in
parallel; a single agent working alone does not need them.

| Document | Reader and purpose |
|---|---|
| [Manager startup](manager.md) | Establish the base, allocate ownership, collect comparable evidence and integrate. |
| [Independent-agent startup](independent.md) | Start one assigned experiment, run checks and return a concise result. |
| [Adaptive experiment rounds](../workflows/experiment-rounds.md) | Retrieve prior findings, discover a mechanism, choose a candidate and reflect on the next team. |

Reusable templates: [round record](templates/round.md), [discovery brief](templates/discovery.md),
[candidate decision](templates/candidate.md), and [structured learning](templates/learning.json).

Current experiment notes live in `experiments/<name>.md`; `lab new` creates the four-field template. Dated history
belongs in [handoff/](../handoff/README.md). The [knowledge map](../README.md) links deeper explanations.
