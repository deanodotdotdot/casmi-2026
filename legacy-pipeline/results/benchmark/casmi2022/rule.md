# The rule of the CASMI 2022 held-out read (written before any method was run on it)

Branch `data-casmi2022`, 3 November 2026. The set: the CASMI 2022 challenge's 497 structures, mapped to their scans by
`clean/casmi2022.py` and classified by `scripts/casmi2022_classify.py` (`molecules.csv`, `classification.json`). Nothing
here chooses a final or changes a registered variant: the read describes how the shipped pipeline behaves on labelled
natural-product spectra that are not library molecules, next to the dev-set readings it was selected on.

## The query set (`benchmark/casmi2022.py build`)

- One molecule per metric key (the scorer's key of the key's SMILES); a molecule with two key rows (the same compound in
  both polarities) gets both rows' spectra, as the hidden test gives a molecule several adducts.
- Per key row, the scans the mapping kept (10 ppm, 0.2 min, at least a tenth of the apex's total ion current) are
  clustered by spectral similarity (average linkage on the 0.01 Da binned cosine of square-root intensities, cut at a
  cosine of 0.75) and the clusters ranked by their summed ion current; the strongest scan of each of the first three
  clusters is a query spectrum. The scans of a precursor rotate through up to three fragmentation patterns (SOURCE.md), so
  this gives a molecule up to three spectra per adduct, like the test's energy lists, instead of 45 replicates.
- Rows in `test.parquet`'s exact schema: raw peak lists divided by the base peak and the base peak kept, the scan's
  measured precursor m/z, the adduct in the cleaning's spelling, `instrument_type` "Orbitrap", energies null and units
  "unknown" (the copy has none). The serving path cleans them itself; no scorer cleans twice.
- Ids: `c22_` plus eight hex characters of the metric key's sha1; `s_` plus ten of the run and scan number.

## Methods, each run once per condition

- `merge_rerank_combined3_regroup_top300` (S1, the submitted final) and `merge_rerank_combined3` (the other final),
  through the serving code (`predict.run.predict_merge` reproduced by `benchmark/casmi2022.py run` with the library
  mask the condition needs; the driver's unmasked lists must equal `predict/run.py`'s for every molecule, checked
  before any reading), with the full cleaned library, the AB pool, the kernel's `pool_counts.parquet`, the shipped
  checkpoint and tier-A embeddings, GLACIER on 4 threads with its default cache.
- Anchors: `merge_prior` (S4) and `cosine_padded`.

## Conditions

- **served**: the library and the pool exactly as shipped. The CASMI spectra themselves are in neither (the source is
  held out). A molecule in the cleaned table is class 1 here (its other public spectra are visible); a molecule outside
  it is class 2 when the pool holds it and class 3 otherwise.
- **hidden**: the 105 molecules of the cleaned table with every library row of their metric key hidden (the class-2
  condition of `benchmark/conditions.py`, by key instead of the frozen definitions); run on those molecules only.

## What is reported, per method and condition

MRR@25 with its 95 % bootstrap interval, hit@1, hit@25 and the formula of the top guess (`benchmark/scorer.py`), over:

- the 392 molecules outside the cleaned table ("new"), and by would-be class: A (in COCONUT or biology-linked), B
  (a PubChem CID and no such flag), 3 (in neither);
- new and GLACIER-clean (391; the one MassSpecGym molecule left out), by would-be class;
- the 105 molecules in the table, served (class 1) and hidden (class 2), and the GLACIER-clean subset of them;
- the collection (AnalytiCon, eMolecules) and the mass bin (below and from 348 Da) of the new molecules;
- S1 minus `merge_rerank_combined3`, paired over the same molecules, per group.

The per-molecule tables go to `results/benchmark/casmi2022/<method>_<condition>.per_molecule.csv` and the summaries to
`reads.json` and the README. The dev-set numbers they sit beside: for S1 on the GLACIER-clean dev set, would-be A about
0.85, the regrouped would-be B about 0.58 (`results/rankers/scope/candidates_vs_combined3.md`); S5's class 1 over
molecules with references 0.86 (`docs/evaluation/rankers_review.md`).

## What the read may not do

Tune anything, choose between the finals, or be read twice with a changed setting. A second read of this set under
another rule needs the user's decision, as the final slice's reads do.
