# Discovery record

Started 2026-11-07 around 15:08 UTC. Scope: formula/topology reconstruction,
three independent candidates, CPU affinity 3–5. No comparative candidate DEV
read was used to choose the mechanisms or budgets.

Read POLICY, independent-agent workflow, experiment-round workflow, assignment,
novel30 reflection/results/decisions, round11 reflection, round10 positional-isomer
and ring-topology outcomes and implementation, novel30 branch relocation and
double-bond migration, the shared Candidate/channel contracts, input preparation,
scoring/cost readers, other_data.md, and the scout's preliminary and final reports.
Read the manager's evolving update including the FOAM lead and historical proxy
composition. The harder synthetic conjugate proxy is not the hidden-test distribution.

The old generator excludes delta masses below .5 Da. Prior positional isomers
move one terminal group; branch relocation moves one 2–6-atom branch; ring edits
open/close a carbon ring at ±H2. None is degree-preserving two-edge reconnection
or coordinated element/bond-order reassignment. The first two trials therefore
use a distinct zero-mass search space. They still require eligible visible seeds;
no low-ranked database answer is assumed to be available.

The third trial removes that seed requirement. It infers neutral formulas from
observed mass, ranks a bounded formula list by query peak support, and constructs
graphs from a static <=6-heavy-atom vocabulary. No corpus-derived fragment,
answer core, benchmark structure, trained generator or external checkpoint is
needed. This avoids a new ingestion or representation-training dependency.

Primary sources verified directly on 7 November 2026:

- [FOAM](https://arxiv.org/abs/2602.07709), [author code](https://github.com/coleygroup/foam): formula-constrained graph evolution motivates the connectivity search. The author code and eligibility caveats are verified in the scout's source audit. No NIST demo, simulator weights or truth-dependent seed filtering is used.
- [DiffMS](https://arxiv.org/abs/2502.09571): motivates composition constraints. Its known-formula diffusion model is not reproduced here; inference errors remain in our pipeline.
- [MIST-CF](https://arxiv.org/abs/2307.08240): motivates observed-peak subformula support. We reuse the existing deterministic formula scorer, with no MIST-CF weights.
- [RDKit official graph operations](https://www.rdkit.org/docs/GettingStartedInPython.html): sanitization, valence, Kekulization and graph-edit primitives.

Feasibility findings: synthetic examples cover every mechanism and formula/mass
invariants; deterministic generation and answer-input rejection are tested.
Synthetic larger structures took about .06–1.34 s per arm/query before metric-key
deduplication and scoring. All 10 targeted tests pass. One initial test incorrectly
expected a two-swap product from the one-swap primitive; it was split into explicit
one-swap and composed-two-swap assertions without changing the mechanism.

The manager flagged full Cartesian-product materialization in the initial
atom/bond prototype. Before any candidate read it was replaced by a lazy indexed
coprime traversal, with a large-parent deterministic-prefix test. The 4096 proposal
budget now bounds enumeration work as well as evaluated proposals.

The jobs, deep class1 and deep class3 inputs match historical round10 SHA256 pins.
Historical merge_params and channel model hashes match the old validation record.
The twin-mask audit finds no visible query twins in class1 or class3. Exclusion
files are present; final IDs are read only as exclusions. There is no new training
or negative pool to audit. See [discovery_audit.json](discovery_audit.json).

Scoring feasibility differs: graph trials have real parent/edit provenance and
can use the frozen channel with its default prior for unseen edits. Parent-free
beam products cannot supply those features honestly. Its preregistered compatible
ranking uses the existing frag2 weighted explained-intensity score, explicitly
uncalibrated, with the same fixed threshold and insertion slots. This is reported
separately from frozen-channel evidence; coverage is always measured first.
