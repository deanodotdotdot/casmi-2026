# Source/family lineage and inference diagnostics evidence

The implementation is mechanically validated. It does not promote a model or
establish clean transfer. All numerical claims below come from
[summary.json](summary.json), [validation.json](validation.json),
[training-smoke.json](training-smoke.json), and the sealed artifacts they hash.

The final source graph executed all six stages and then reused all six. It used
the same two previously explored natural-product development molecules as phase
one: four measured spectra, 1,178 permitted library rows and 28,648 pool rows.
Both methods' entire submitted lists match phase one and separate trace-disabled
replays byte for byte. The exact lists are [candidate.csv](candidate.csv) and
[baseline.csv](baseline.csv).

The trace observed 9,926 retrieval candidates before the keep limit, 700 after it,
600 reranker candidates, 38 generated candidates before/after the final generator
cap, and one insertion. Coverage at those observed boundaries was one of two;
conditional MRR was 0.5, while unconditional MRR remained 0.25 over both targets.
The other target remained a retrieval/generation miss at the observed boundaries.
The generator's earlier edit-product/relative boundary is unknown, so this is not
an exhaustive generation claim. Stage counts aggregate observed events; read their
availability fields before interpreting zero totals. [diagnostics.json](diagnostics.json)
retains per-target availability and failure classification.

The frozen registry retains two underlying molecule clusters, two scaffold family
clusters, and the explored source status. This single-source, two-target smoke
measures neither source shift nor independent chemical-family generalization.
Legacy model, fitted-feature, prior and generator corpus exposure stays unknown;
component audits are in [result.json](result.json) and the prediction lineage files.
No independent naturally absent cohort was enrolled.

The separate staged fitting smoke uses explicit synthetic chemistry and a real
XGBoost optimizer. Its opt-in frozen split filtered four query IDs to three actual
training IDs and recorded 12 consumed candidate rows and one negative key. An
allowed-but-absent ID stayed out of the receipt. A second staged request rejected
heldout supervision before creating a model. Representation tests exercise actual
sampling, successful negative fingerprints, confirmation removal from validation
candidate windows, and distinct best/last gradient cutoffs. Final model-selection
observations are bound to the selected best checkpoint while retaining its earlier
gradient cutoff.

Verification: 121 focused competition/stage/legacy-serving tests passed with one
skip; 62 representation tests passed with one skip; `lab check` passed 10 and
doctor passed 70 with the existing champion-code warning. The shared native
Torch/XGBoost environment crashes when both are imported in one process; the
manager reproduced it on main, so their suites were run separately. The exact
commands, logs and minimal reproducer are retained in [validation.json](validation.json).

The full 93-million-row pool operational check, independent chemistry, upstream
corpus reconstruction, and production-scale training remain pending. No new
final-slice/CASMI model reads, downloads, uploads, submissions, champion changes or
pushes were performed. The staged training and raw replay scripts in this folder
reproduce the bounded mechanical checks using fresh private output directories.
