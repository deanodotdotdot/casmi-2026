# dn15-lit

## Hypothesis

Primary literature identifies implementable mechanisms that expand de novo candidate coverage beyond the null graph-edit round.

## Outcome

Completed a primary-literature search and source audit. Proposed fifteen mechanisms across fragment/scaffold assembly, query-inferred formula construction, learned masked completion, spectrum-supported assembly and uncertainty-aware search. FOAM supplies the closest open algorithm reference for formula-constrained graph evolution; modern FRIGID and MS-GPT releases support more expensive future work after local training-overlap audits.

Verified that current FRIGID, DiffMS and MIST releases differ from some historical local pointers, and that FRIGID/MS-GPT authors have revised their reported results after encoder corrections. No external checkpoint is cleared for local evaluation by this report. The harder GNPS combinatorial proxy is explicitly distinguished from novel natural products in the hidden test. No new score, data payload, serving change or submission was produced.

## Evidence

- [Research report](../results/dn15/literature/README.md): twelve primary papers, practical prerequisites and model eligibility findings.
- [Worker brief](../results/dn15/literature/preliminary.md): five families and fifteen concrete proposed trials, with failure modes and query-only input constraints.
- [Source audit](../results/dn15/literature/source_audit.json): pinned official README revisions, verified Zenodo metadata/checksums, and unresolved overlap questions.
- Startup: `lab check` passed ten checks. `lab doctor --code-only` reported the existing champion parameter mismatch; no hashes or champion files were changed. Documentation only; no full test suite required.

## Revisit when

Revisit after the fifteen development trials identify whether reach, formula inference or ranking is the active bottleneck, or when a complete leakage-clean encoder/decoder/simulator training inventory becomes available. Assess corrected model releases using query-inferred formulas and the local exclusion sets before claiming applicability.

## Completion receipt

Recorded by `lab finish` at commit `7ecdf78ea962a84eacf623399a8969ffdcaf71c7` (`experiments/dn15-lit.result.json`).

- `/home/dean/mass-spec-dn15-lit/results/dn15/literature/README.md` — SHA256 `db849c81c0e879758f442ac2bffcce637c47f00d6ab141c6cd02ff2b2c865ae9`
- `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` — SHA256 `b1baf21e4e604772c4c151584e1fc49f8e3d81bbb0f89c75e90245ee597a1bf5`
- `/home/dean/mass-spec-dn15-lit/results/dn15/literature/source_audit.json` — SHA256 `62dae062c7563efe68ce5286e6bec0d6b812623fa618424cf874490851b7c6a3`
