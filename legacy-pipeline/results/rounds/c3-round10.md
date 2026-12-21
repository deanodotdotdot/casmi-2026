# Round: c3-round10

## Question and starting point

Can new candidate-generation mechanisms improve class-3 reach where the earlier
analogue-edit channel struggled? Ten experiments requested on 6 November 2026.
Baseline revision 716e29f, champion v20 (pool-only; class-3 reach zero). The
unchanged class-3 generator is the informative control for these mechanisms.

Previous reflection: [gap2](../gap2/README.md). Relevant class-3 history and exact
candidate decisions are recorded in [DECISIONS.md](../c3_round10/DECISIONS.md).
This round changes generation and selection before learned ranking, unlike the
previous GLACIER and ISDB extensions. The hidden test's chemistry remains unknown.

## Roles and information flow

One agent, isolated checkout `/home/dean/mass-spec-c3-round10`, branch
`lab/c3-round10`. Owned paths: `rankers/class3_round10/`,
`tests/test_class3_round10.py`, `build/c3_round10/`, `build/radius/`,
`results/c3_round10/`, this record and `experiments/c3r10-*`.
Read-only common inputs come from `/home/dean/mass-spec`.
No agents spawned. Multiprocessing uses the 32 available CPUs; this is process
parallelism within one experiment implementation. The running submissions are
outside this checkout and outside this round's actions.

Discovery was bounded to the prior round, class-3 experiments and generator,
radius and scoring implementations. Candidate choices were recorded before
comparison. Structural invariant tests run before the chemical screen.

## Reflection after the round

All ten screens and the predeclared ranking follow-up completed. Full evidence,
paired intervals and exact/radius novelty distributions are in the
[round report](../c3_round10/README.md).

| Observation and evidence | Bottleneck and uncertainty | Workflow decision | Evidence wanted next |
|---|---|---|---|
| Precursor-compatible references improve retained reach and frozen-channel MRR in both conditions ([readings](../c3_round10/readings.json), [ranking](../c3_round10/ranking.json)). | Spectral neighbors that cannot satisfy the edit-mass constraint waste the reference budget. Hidden-test chemistry and class-1/2 insertion cost remain unknown. | Keep this candidate fixed for a broader comparison. | Class-1/2 cost and end-to-end serving parity. |
| Conjugate exchange and conjugation-plus-core edits add answers; the difficult proxy gains little from most mechanisms. | The transformation set remains too local for many truly novel structures; this explanation is consistent with the evidence, not established for the hidden test. | Preserve the new chemical routes as independent candidates. | Ranking on their expanded candidate sets, with no speculative combination. |
| Diversity trades hits, fragment preselection changes almost nothing, and ring-topology edits add no answer on this panel. | Different mechanisms have different prerequisites. The baseline rarely loses an answer at its cap. | Record scoped nulls rather than repeating parameter sweeps. | A larger candidate population or a specific retrieval diagnosis before revisiting. |
| Baseline candidate counts and MRR match the historical reader on all paired rows ([validation](../c3_round10/validation.json)). An audit caught a non-serving SMILES fallback before interpretation. | Shared radius structure caches are not automatically identical to the serving structure source. | Keep explicit input-source parity audits. Preserve superseded evidence. | Continue using exact scorer identities, source hashes and private outputs. |

Scientific finding: mass feasibility is a useful retrieval-budget constraint,
and its generation improvement survives the frozen channel ranking. This is
adaptive DEV evidence from a balanced panel. It does not establish the hidden
test mix, an independently confirmed gain, or acceptable class-1/2 costs. The
hard proxy's ranking gain is only one answer in each condition.

Process finding: a single agent with shared generation machinery could finish
ten distinct, preregistered mechanism screens and a ranking follow-up cheaply.
No role expansion was needed. The prior radius reader provided a strong parity
anchor; candidate reach and ranking needed separate measurements.

Next decision: continue the fixed mass-feasible candidate with cost/serving
evidence; retain conjugate exchange as the next chemical mechanism to rank.
No submission, promotion, model registration or champion update was performed.
