# Competition evaluation integration review

The manager reviewed three sequential GPT-6 Astra xhigh assignments and retained
their separate implementation, validation and completion records:

- [Submission judge and panels](../competition-judge-panels/README.md): pinned
  organizer scoring, physical permitted views and complete ranked-list comparison.
- [Training lineage and diagnostics](../competition-lineage-diagnostics/README.md):
  frozen source/family membership, actual model-bound exposure and truth-free traces.
- [Decisions and retrospective replay](../competition-decisions-replay/README.md):
  predeclared objectives, paired clustered uncertainty and prospective read controls.

[review.json](review.json) records the manager's checks and merge revisions. The
manager independently reviewed the retained organizer function ASTs, exercised
the affected tests, checked completion-evidence hashes and inspected real bounded
raw-serving results. Review found and corrected status-manifest handling,
consumed-versus-eligible lineage, model-selection cutoff accounting, full-list
trace parity, policy binding and confirmation-read ordering issues.

The [decision workflow](../../../docs/evaluation/competition-decisions.md) is the
operational entry point. Its recipe generator resolves source files in the current
checkout. Completed historical recipes retain their original paths and evidence;
the corresponding worktrees have been kept.

Mechanical validation does not establish class3 competition transfer. The bounded
smoke covers two already explored natural-product molecules. Existing models have
unknown upstream training exposure, independent naturally absent chemistry is not
available, and the full 93-million-row pool has not been operationally validated.
The new decision output makes those gaps explicit instead of promoting a proxy
gain. Legacy suite behavior, the champion and existing final/CASMI read rules remain
separate. No new final/CASMI model reads or external submissions were performed.

The shared environment has a native PyTorch/XGBoost coexistence crash. The manager
reproduced it on main without repository imports; its suites were validated in
separate processes. [native-runtime-repro.json](native-runtime-repro.json) records
the minimal reproduction. The shared environment was not modified.
