# Class-3 round: ten generator experiments

Recorded before any comparative DEV reading, 6 November 2026 at 22:53 UTC. Base revision:
716e29f. The user's request was ten new experiments focused on class 3 while the
two Kaggle submissions run. This checkout does not submit or modify their work.

## Discovery and prior evidence

The prior class-3 channel, radius, simulated-feature and ISDB-reference experiments
established low generation reach, particularly on the would-be-3 proxy. Added
GLACIER features changed rank slightly; ISDB added a few reachable answers.
See `results/rankers/class3/README.md`, `experiments/c3-radius.md`,
`experiments/c3-simfeat.md`, `experiments/c3-isdbref.md` and
`docs/evaluation/class3-evaluation.md`. The previous round's reflection is
`results/gap2/README.md`. Searches of experiment notes and class-3 result narratives
found no comparative readings of the ten mechanisms below. This is repository
novelty, not a claim about the research literature.

The generator currently excludes same-mass relatives, edits only the first 20
spectral analogues, limits pairs to core transformations, and caps at 300 by edit
count and relative rank. These are concrete targets for new experiments.

## Common design, fixed before reading

600 tier-1 DEV molecules: 200 sampled without replacement from each would-be
A/B/3 stratum, seed 20261106. No final-slice evaluation or held-out panel reads.
Each arm is an independent change against the unchanged class-3 generator, with
20 edited relatives, 300 candidates, 5 ppm and existing product/intermediate caps
unless explicitly stated. No fitting or training. The v20 champion's pool-only
class-3 reach is zero by construction; the more informative development control
is the shipped class-3 generator.

Read exact and radius t=0.7, with each set's full visible-library nn_lib distribution.
Radius references come from the established depth-1000 post-filter approximation;
record truncation rather than treating this as a fresh search under every mask.
Only evaluation/hiding sees answer structures. Retrieval uses observed spectra and
precursor consensus mass. The radius answer is never supplied to a generator.

Primary: answer reach among the 300 retained candidates, paired by molecule.
Secondary: uncapped reach, gains/losses, candidate counts and generation time.
Labels require the competition's canonical-tautomer metric key AND heavy-atom
composition. A bond-order-free heavy graph rejects impossible identity matches
before this exact calculation. This is a generation screen, not MRR, not a board
estimate and not independent confirmation. Balanced-panel means are not estimates
of the unweighted full DEV mean. Bootstrap intervals are descriptive and unadjusted
for testing ten mechanisms.

| Experiment | One fixed candidate | Hypothesis |
|---|---|---|
| mass_feasible | First 20 mass-compatible references within the visible depth-1000 list | Spectral neighbors that cannot make the observed precursor waste the reference budget. |
| diverse_relatives | Greedy reference diversity at Morgan similarity <0.8 within depth 1000, retaining 20; fill unused slots in spectral order | Repeated close relatives consume the budget without covering new structures. |
| fragment_preselection | Rank all baseline products by frag2 weighted fragment evidence before retaining 300 | Lexicographic preselection removes useful isomers before spectral ranking. |
| conjugate_core | Permit a non-core conjugation and a core edit together | Modified conjugates need both a conjugation and a small scaffold change. |
| conjugate_exchange | Permit removal of one non-core conjugate and addition of a different family | Related conjugates can be reached by replacing their attached group. |
| triple_core | Three edits from CH2/O/H2/C2H2O, all unique orders, excluding opposite directions of one family | Some analogues need three small changes. |
| positional_isomers | Add relocation of terminal OH/NH2/methyl to carbon sites with H, same precursor mass | Same-formula relatives currently receive no edits. |
| backbone_homologation | Add internal C-C methylene insertion/deletion, including rings | Terminal chain edits cannot change internal chain or ring size. |
| heteroatom_exchange | Add aromatic CH/N and aliphatic O/NH substitutions | Element substitutions connect analogues outside the biotransformation table. |
| ring_topology | Add carbon closures making five/six-member rings and opening single C-C ring bonds | Hydrogenation rules cannot change ring topology. |

Graph arms add their valid, mass-matched products to baseline products, then use
the same cap. They may lose reach through competition for the cap. The extension
arms keep the same baseline single/pair combinations. Timing is diagnostic:
shared baseline and caches make it unsuitable as a clean isolated runtime study.

Fallback: only a failed implementation invariant triggers a correction and rerun
before scientific reading. A null result does not trigger parameter changes.
If one arm gains capped reach under both conditions, select the largest radius
gain (then exact gain, then fixed arm order) for a separate, dated ranking follow-up
using the frozen channel model. This follow-up is adaptive DEV evidence.
