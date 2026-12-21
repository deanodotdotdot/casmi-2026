# c3-ab: the class-3 channel with GLACIER features (A) and ISDB relatives (B), made servable for one submission

## Hypothesis

The class-3 channel with GLACIER candidate features (A, `results/rankers/class3_simfeat/`) and ISDB simulated-spectrum
relatives (B, `results/rankers/class3_isdbref/`), served by one implementation shared with the tables, can be submitted
safely: every existing variant is unchanged, and the new variant runs end to end on the kernel's path.

## Outcome

Built and checked under the scope the user set on 6 November 2026 (no tier-1 read, cost reads, end-to-end skew check or
runtime gate). See [results/rankers/class3_ab/README.md](../results/rankers/class3_ab/README.md) for the verdict,
the fit's out-of-fold statistics and the subset checks. Board: 0.399 against P's 0.404 (kernel v19), inside the
floor; not kept, the variant unregistered on main.

## Evidence

[results/rankers/class3_ab/](../results/rankers/class3_ab/): `fit.json`, `subset.json`, `tables_t2.json`,
`dataset_manifest.json`; code `predict/class3/{glacier,isdb,channel}.py`, `rankers/class3_ab/`; tests
`tests/test_class3_ab.py`.

## Revisit when

If the channel is to be selected on evidence: the dropped pre-registered
tier-1 read (exact and r0.7 with `nn_lib`), the costs against P and the end-to-end skew check are the missing pieces.
