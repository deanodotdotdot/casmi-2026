# Pipeline refactor

Design and research notes for expanding the candidate molecule pool, predicting synthetic spectra, and measuring
where candidates are lost. This README summarizes the current scope and links to the proposals and reusable code.
[POLICY.md](../../POLICY.md) remains the repository's policy; these notes do not change it.

The objective is:

> Expand the candidate pool with known and computationally generated 2D molecular structures, stored as SMILES
> and deduplicated using the competition's structure-normalization procedure. Then predict spectra for those
> structures.

## The pipeline we are building

Four stages. The work is in the arrows, not the boxes:

```
spectra  ->  neutral mass  ->  candidate formulas  ->  candidate isomers  ->  ranked list of 25  ->  submit
```

| stage | what it produces | state on 9 November 2026 |
|---|---|---|
| **spectra → neutral mass** | one calibrated neutral mass per spectrum, per plausible adduct | **exists.** The adduct table and mass model are verified to a median error of at most 2.49 ppm per adduct ([README.md](../../../README.md), "Adducts"); the timsTOF calibration is in `results/rankers/window/`. |
| **neutral mass → candidate formulas** | every molecular formula the mass allows, complete by construction | **exists as a development stage, not in serving** (9 November 2026): [`pipeline/formula/`](../../../pipeline/formula/README.md) enumerates, per query, every formula within ±10 ppm of each spectrum's neutral mass under the physical validity rules alone, and its recall reading finds the answer's formula for every test-like tier-1 molecule ([results](../../../pipeline/results/formula/README.md)). Serving still selects candidates by mass straight out of the pool (`pool/windows.py`). Design and decisions: [per-query formula enumeration](../../../pipeline/docs/per-query-formula-enumeration.md). |
| **candidate formulas → candidate isomers** | 2D structures for each formula: the pool rows carrying it, plus generated ones | **the hard stage.** The pool lookup exists; formula → structure generation does not. The existing generator (`predict/class3/`, 134 biotransformations) edits a known relative, which is structure → structure — a different entry point. |
| **candidate isomers → ranked list → submit** | up to 25 ranked SMILES per molecule, deduplicated by the competition's metric key | **exists and is Kaggle-proven.** The contrastive ranker, the re-ranker trees with their scorers, and the plumbing that scores non-pool candidates and splices them into a served list (`predict/rerank.py`, `predict/merge.py`). |

Simulated spectra from the forward models belong to the **last** stage, not to pool construction: their measured
value here is separating same-formula isomers, where within-group AUC runs 0.78–0.94 on pool rivals
(`results/rankers/glacier/`, `results/rankers/iceberg/`, `results/rankers/isdb/`). GLACIER is already in the
champion as a scorer.

**The governing constraint is crowding, not reach.** A perfect formula oracle would recover only 4 of the 48 CASMI
would-be-B answers that fall below rank 300, because a median 99.6 % of the window rows above each of those answers
already carry the answer's own formula (`results/rankers/formula/README.md`), and a formula is already present for
98.4 % of the absent cohort and 96.4 % of post-2024 molecules
([report](../../reports/Candidate%20molecule%20pool%20generation.md)). So the formula stage buys completeness
cheaply, while the isomer stage sets the cost: every added candidate in a mass window prices at roughly 0.0015 of
board score unguarded, and tier B's 0.6 tier factor is the only protection measured to carry many rows cheaply
(`results/merge/tierb/README.md`). Every generated library read so far — GNPS multiplex tier C, MINE 2.0, DeepMet,
SwissLipids, the 67 M NP-like set — was net-negative on the estimated board or inside the public noise floor. The
per-formula isomer budget, not pool size, is the quantity to measure before building at scale.

## Scope and implementation status

The [research discussion](agent_a.md#clarification-questions-and-user-replies) establishes two scope decisions:
build an **offline pool first**, with query-conditioned generation as a later extension, and give **known and
newly generated structures equal attention**. The methods below are research recommendations; the complete
expanded-pool and synthetic-spectrum pipeline is still a proposal.

| Workstream | Proposed direction | Existing implementation and evidence |
|---|---|---|
| Known compounds | Refresh and reconcile permitted sources; distinguish structures missing from the pool from existing structures missing simulated spectra. | [Pool builders](../../pool/build.py) and [pool coverage](../../results/pool/README.md). |
| Generated structures | Compare reaction and family-based expansion with a published natural-product-like generated library; consider training a generator after measuring incremental coverage. | The [class-3 generator](../../predict/class3/generate.py) already applies reaction edits to query-specific library relatives. Broad offline generation and formula-preserving edits require extensions. |
| Synthetic spectra | Evaluate GLACIER, FIORA, ICEBERG and CFM-ID 4 as proposed simulators, with model-specific structure, adduct and energy coverage. | [GLACIER](../../predict/scorers/glacier/__init__.py) and [ICEBERG](../../predict/scorers/iceberg/__init__.py) have local simulators/scorers. [ISDB integration](../../predict/class3/isdb.py) consumes precomputed CFM-ID 4 spectra; it does not simulate arbitrary new structures. FIORA and a general CFM-ID 4 generation path remain proposed. |
| Evaluation | Separate pool coverage, retrieval losses and ranking quality while retaining MRR@25 as the competition metric. | [Stage-recall design](stage-recall-and-hit-at-k.md), the [competition judge](../evaluation/competition-judge.md), and the existing [scope](../../rankers/scope.py) and [gap-anatomy](../../rankers/gap_anatomy/anatomy.py) tools. |

Existing components are starting points, not evidence that the combined design improves predictions. In particular,
the [ICEBERG experiment](../../results/rankers/iceberg/README.md) did not adopt its stacked candidate.
Simulator eligibility depends on the particular data and checkpoint; use the recorded
[eligibility rulings](../../../other_data.md#eligibility) and [data policy](../../POLICY.md#data).

## Proposed work order

1. **Normalize and inventory candidates.** Retain source or generation provenance, deduplicate by the competition
   identity below, and measure each source's additions against the current pool. Generate structures first and
   derive their formulas where possible.
2. **Compare expansion methods before full simulation.** Measure held-out structure recovery, formula and scaffold
   coverage, and candidate crowding. The [research answer](agent_a.md#research-answer) gives the method shortlist
   and proposed chemistry bounds; those sampling defaults are not additional competition rules.
3. **Choose simulation coverage.** Decide which structures, models, adducts and energies to simulate. Pool
   membership and spectrum availability are separate: a known molecule can become newly useful without adding a
   new pool entry.
4. **Integrate retrieval and ranking, then compare complete predictions.** Reuse the
   [shared scorer interface](../../predict/scorers/__init__.py) so tables and serving compute the same features.
   The [pipeline-stage inventory](../workflows/pipeline-stages.md) describes the current inputs and outputs.

## Evaluation conventions

Count one prediction unit per `molecule_id`, including empty windows and unretrieved answers, and match against
any accepted structure using the competition identity. Report stage recall and hit@k alongside MRR@25, with paired
comparisons on the same molecules. The [stage-recall note](stage-recall-and-hit-at-k.md)
describes the proposed diagnostics and the existing functions to extend.

One qualification to that note matters for implementation: **a scorer's scope is not necessarily a candidate
cut**. [GLACIER's scope](../../predict/scorers/glacier/_scorer.py) selects candidates receiving simulation
features; [the re-ranker](../../predict/rerank.py) can still return candidates outside that scope. Do not assume
its scoring-scope recall bounds final hit@25. Recall pass-through ratios require nested survivor sets, and
`MRR@25 = retrieval recall × MRR given retrieval` requires the final list to draw entirely from that retrieval
set. Generated-candidate insertion must be accounted for separately.

Use the [class-3 evaluation guidance](../evaluation/class3-evaluation.md) for exact and radius readings and
training-exposure limitations. The [competition judge](../evaluation/competition-judge.md) evaluates complete
predictions when the candidate pool or architecture changes; fixed-candidate tables alone cannot measure newly
retrieved answers. These diagnostics are evidence. [POLICY.md](../../POLICY.md#scientific-integrity) defines
the champion by the best public Kaggle score and the [submission requirements](../../POLICY.md#before-a-kaggle-submission).

## Molecular formula, structure and SMILES

Use **"2D molecular structure, represented as a SMILES string."** The molecular structure is the chemical object;
SMILES is a way to write it down.

- **Molecular formula:** which elements are present and how many atoms of each.
- **2D molecular structure:** how those atoms are connected, including bond types.
- **SMILES string:** a text representation of that structure. Several different strings can describe the same
  molecule.

For example:

| Formula | SMILES | Molecule | Relationship |
|---|---|---|---|
| C₂H₆O | `CCO` | Ethanol | One structure |
| C₂H₆O | `OCC` | Ethanol | A different string describing the same structure |
| C₂H₆O | `COC` | Dimethyl ether | A different structure, with the same formula |

Ethanol and dimethyl ether are **constitutional isomers**: they contain the same atoms, connected differently.
They have different chemical properties and can produce different fragmentation spectra.

## What "new" means

A new structure does not need a new molecular formula. Many useful candidates will be previously unlisted
arrangements of familiar formulas. Distinguish these three meanings of "new":

- **New SMILES string:** might simply be another spelling of an existing molecule.
- **New structure:** a different molecular connectivity, potentially sharing a formula with known molecules.
- **New formula:** a different elemental composition. This is not required for a new structure.

When discussing novelty, name the reference: **"structures absent from our current pool"** or **"structures absent
from PubChem"**, for example. Neither necessarily means a previously unknown molecular formula or a molecule
never discovered by anyone.

## Competition identity and deduplication

For this competition, the scorer canonicalizes tautomers and compares the first InChIKey block (InChIKey14).
It therefore treats stereoisomers and recognized tautomer forms as equivalent answers. Count distinct candidates
and measure novelty using that same normalization procedure, rather than SMILES string equality or formula
equality. See the [official matching definition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation).

The repository's [competition judge](../evaluation/competition-judge.md) documents the scoring contract;
[`predict/merge.py:metric_key`](../../predict/merge.py) implements the serving-side candidate key. An InChIKey14
computed before the required normalization is not necessarily the competition's key.

## Notes and references

| Document | What it covers |
|---|---|
| [Per-query formula enumeration](../../../pipeline/docs/per-query-formula-enumeration.md) | Design of the mass → formula stage: why it is enumerated per query rather than materialised as a pool, the bounds policy, and what decides its completeness. Reference enumerator in [`pipeline/formula/`](../../../pipeline/formula/README.md). |
| [Candidate molecule pool generation](../../reports/Candidate%20molecule%20pool%20generation.md) | The research report behind both: reach, crowding, usable generators, recommended numeric bounds, and the rules and compute budget. Notes in `research_notes/`. |
| [Agent A: candidate molecule pool research](agent_a.md) | Original prompt, scope decisions, method shortlist, proposed chemistry bounds, and terminology discussion. |
| [Stage recall and the hit@k curve](stage-recall-and-hit-at-k.md) | Proposed retrieval and ranking diagnostics, code to reuse, and acceptance examples; read with the scoring-scope qualification above. |
| [Current candidate pool](../../results/pool/README.md) | Existing sources, coverage and candidate crowding. |
| [Pipeline stages](../workflows/pipeline-stages.md) | Current stage commands, artifacts and input dependencies. |
| [Competition judge](../evaluation/competition-judge.md) and [class-3 evaluation](../evaluation/class3-evaluation.md) | Complete-prediction evaluation and limits of novelty measurements. |

Keep this index current when adding a refactor note. Link implementation claims to code and measured claims to
committed evidence; keep research proposals distinct from implemented behavior.

[Knowledge map](../README.md)
