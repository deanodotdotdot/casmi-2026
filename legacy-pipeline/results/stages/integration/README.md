# Staged workflow integration — 5 November 2026

Items 1–4 are integrated: the reusable graph runner, real champion recipes, verified baseline bundles and reusable
molecular computations. [Verification](verification.json) records the manager's independent checks.

- Full repository and new adapter suite: 751 passed, 28 skipped. The later visibility membership fix passed six
  score-adapter tests and the real scorer parity matrix. [Replay harness](verify.py):
  `/path/to/python results/stages/integration/verify.py --input-root /path/to/shared-repo` from the checkout root.
- Full preflight: 70 checks passed; existing serving-code drift from the champion's older pinned revision remains
  explicitly reported. This integration changes no serving modules, champion artifacts or evaluation policy.
- Real champion: all five readings, slices, per-molecule values, promotion and 1,619 eligible IDs exactly match the
  authoritative evaluator. [Champion evidence](../champion/README.md) also checks all candidate ranks, all four scorers on
  complete representative groups, and real-data legacy training parity.
- The manager's cold graph executed 21 unique computations and reused 16 identical stage recipes; the warm graph
  reused all 37 stages. Recorded execution after planning was 101.17 seconds versus 1.09 seconds. This excludes
  planning/hash time and is not a model inference benchmark.
- [Bundle evidence](../bundles/README.md) verifies 94 assets and selective one-stage overrides. The published bundle
  was copied without changing its manifest bytes to the main checkout's `build/lab/bundles/`; all assets were verified
  again. Its [pointer](../bundles/published.json) resolves independently of the agent's worktree.
- [Molecular evidence](../representations/verification.json) demonstrates exact GLACIER scoring and partial reuse,
  plus fingerprints and embeddings consumed by the existing ranker. Neural embeddings require compatible ordered
  numerical batches. Existing caches without adequate lineage are not imported automatically.

The main checkout's `build/lab/stage-store/` holds the 21 verified objects from the manager's champion run. Both
`experiments/champion-training-pipeline.json` and `experiments/stage-representations.json` plan with no blocked inputs.
The full champion self-comparison completes with exit code 2 because zero improvement correctly fails promotion.

Historical feature generation and a fresh full champion refit are not claimed. The training smoke check validates
the legacy procedure on real tier-2 inputs; the published champion itself supplies the inference parity baseline.
Candidate generation, a general predictions-based judge, scheduling, retention and cross-machine cache equivalence
remain later work.
