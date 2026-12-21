# mf-detail

## Hypothesis

Detailed candidate-specific fragment-match measurements, raw and formula-group-centred, recover isomer evidence
that the champion's aggregate fragment features lose. Append 28 columns while retaining its fragment chemistry.

## Outcome

No gain in the five-fold crossfit2 recipe. Weighted dev delta -0.0019 [-0.0058, +0.0014]; test-like delta
-0.0033 [-0.0105, +0.0020]. Regrouped/resampled MRR declines by -0.0140 [-0.0286, -0.0007]. The new block takes
2.24% of training split gain. Neither the combination nor second-seed trigger fires. Keep out of the pipeline.
Adaptive development evidence; public-board noise floor 0.03, so these smaller deltas establish no board difference.

## Evidence

[Report](../results/missing_features/README.md), [paired result](../results/missing_features/detail_seed0.json),
[per-molecule rows](../results/missing_features/detail_seed0_per_molecule.csv),
[decision](../results/missing_features/candidate.md), [control](../results/missing_features/control.json).
Code: `predict/scorers/fragdetail.py`, `rankers/missing_features/run.py`. Base `1bd4393`; candidate decision `7277456`.
The subsequent [novelty diagnosis](../results/missing_features/novelty_notes.md) reproduces the other agent's
baseline curves and finds no positive estimate in any regrouped-B similarity band. The no-additional-reference
B effect is -0.0127 [-0.0374, +0.0050]; between-group effect differences remain unresolved.

## Revisit when

A fragment-assignment or intensity signal demonstrably adds information beyond the current cut-based matches,
with a benefit on regrouped refs-0 lists. This null is specific to frag2 enumeration, peak selection and the
crossfit2 tree recipe; it is not a test of every public-notebook fragment setting or a new neural simulator.
