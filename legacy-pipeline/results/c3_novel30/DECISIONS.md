# Thirty fixed class-3 generation experiments

Selected 7 November 2026 before comparative reads. Source base `cd80baa`;
worktree `/home/dean/mass-spec-c3-novel30`, owner `codex-c3`. Kaggle v22 was
submitted separately as entry 58079714 before this round began.

## Discovery and novelty

Bounded discovery read the round-10 edit implementations, the shipped edit table,
the round-11 reflection and class-3 experiment notes. It excluded epoxidation,
sulfur oxidation, O/N exchange, primary amidation, terminal-group relocation,
carbon-chain homologation, carbon-ring closure and the tested retrieval/composition
rules. Thirty candidates are pinned by `rankers/class3_novel30/generators.py`.
They are new implementations/mechanism extensions relative to that recorded
history, not a claim that these transformations are new chemistry. Synthetic
examples must pass before evaluation; no data-derived reaction fitting occurs.

1. Oxime exchange
2. Carbonyl thionation
3. Carbonyl/imine exchange
4. Nitrile hydration/dehydration
5. Nitro/amine redox
6. Carbonyl/gem-difluoride exchange
7. Ether/thioether exchange
8. Aryl amination/deamination
9. Halogen addition/removal (F, Cl, Br together)
10. Halogen exchange
11. Nitration/denitration
12. Cyanation/decyanation
13. Phosphorylation/dephosphorylation
14. Amine/aromatic N-oxide exchange
15. N-formylation/deformylation
16. O/N carbamoylation/removal
17. Sulfamoylation/removal
18. Methylenedioxy bridge exchange
19. Carbonyl oxygen insertion/removal (Baeyer–Villiger graph pattern)
20. Oxime-to-amide rearrangement (Beckmann graph pattern)
21. Alkene/alkyne exchange
22. Aziridine formation/opening
23. Cyclopropane formation/opening
24. Thiolation/dethiolation
25. Amide orientation reversal
26. Double-bond migration
27. Intramolecular lactone closure
28. Intramolecular lactam closure
29. Intramolecular disulfide closure
30. Relocation of a 2–6-heavy-atom branch

## Fixed comparison

Each candidate extends round-10 mass-compatible retrieval independently. Preserve
all of its <=300 candidates and their original provenance, then fill unused
capacity with the new mechanism. This deliberately prevents the reference-budget
regression seen in round 11. Each new mechanism examines the first 20 relatives
with compatible precursor mass among the existing visible depth-1000 list. Keep
original spectral ranks. Use 5 ppm mass tolerance, <=400 products per reaction,
sanitization, single-component and net-charge checks. Do not form combinations
of the new transformations. No fallback or post-read tuning is declared.

The shipped frozen C3 model, feature functions, unknown-edit prior, threshold
0.02 and insertion slots 2/5/10 remain fixed. Changed candidate lists are rescored
because relative features change; identical lists reuse pinned baseline results.
No new fit, representation training, final-slice read or CASMI read is planned.

## Population and evidence

All 2,146 development molecules under exact class 3 and radius 0.7, with each
condition's `nn_lib` distribution and would-be A/B/3 strata. Inputs, masks and
labels reuse the checked prior follow-up protocol; the radius retrieval uses
depth-1000 post-filtering, not an exhaustive rerun of the library search.
Class-1/2 costs use the same 609 held-out cross-fit molecules and five overlapping
cost groups. Do not compare against v20's training predictions.

Record candidate coverage, additional reach, frozen MRR, paired deltas versus
mass-compatible retrieval, changed-list counts, and cross-fitted insertion costs.
Use paired bootstrap 4,000 replicates, seed 20261107. These 30 adaptive screens
are exploratory; unadjusted intervals are descriptive, not independent
confirmation or evidence of superiority after selection. Prefer directions with
gains in both class-3 conditions and no extra costs; report nulls and regressions.
No automatic extra follow-up, merged serving variant or new submission is implied.

Feature/inference work may be skipped only when the answer is unreachable and
the job is outside the cost set: its reciprocal rank is structurally zero. Mark
unmeasured insertion counts as missing. Labels are computed after generation and
never enter generator inputs, truncation, ranking or selection.

## Coordination

The shared lab registry reserves only new `class3_novel30` code/results, one test
module, the round reflection and experiment note/metadata. Claude's primary tree
is on `lab/window` with work under `results/rankers/wasym`; leave it untouched.
No shared serving files, champion files, raw inputs or other agents' processes
will be changed by the experimental run. Main integration is serialized and
rechecks current Git state. The stale champion parameter hash reported by
`lab doctor --code-only` is retained; it follows the already-added opt-in variants
and is not re-blessed. `lab check` passed 10 tests.

Implementation reference: [RDKit reaction SMARTS](https://www.rdkit.org/docs/RDKit_Book.html#reaction-smarts).
