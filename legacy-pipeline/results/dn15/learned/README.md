# DN15 learned structural completion

Three preregistered, executed structure-only learned proposals: matched-pair transfer, attachment-context completion, and scaffold-conditioned two-site motif composition. [Decisions](DECISIONS.md), [summary](summary.csv), [corpus audit](training_primary100000.json), [verification](verification.json), [immutable source audit](source_verification.json), [full test results](full_tests_final.json).

Full adaptive DEV panel: 2,146 molecules, including 1,010 harder would-be-3. Baseline is frozen round10 mass_feasible, exact/radius MRR 0.05079/0.03001. All control candidates were retained, with up to 1,200 additional keys per arm. Coverage and score are separate; unmeasured cells reflect the preregistered no-new-reach stopping rule.

| Arm | Added exact / radius reach | Added hard exact / radius | Δ exact / radius MRR | Worst insertion-cost Δ |
|---|---:|---:|---:|---:|
| [matched_pairs](matched_pairs.md) | 107 / 95 | 29 / 28 | +0.010857 / +0.006198 | -0.006348 |
| [context_completion](context_completion.md) | 304 / 281 | 129 / 121 | +0.009832 / +0.006617 | -0.003006 |
| [motif_grammar](motif_grammar.md) | 14 / 16 | 2 / 2 | -0.002610 / -0.001025 | +0.000539 |

Each arm has an immutable paired table and full raw/capped reach, validity, count/budget/runtime, A/B/hard and nn_lib distributions. Radius t=.7 uses depth-1000 post-filtered visible references. The structure corpus excludes all measured-library identities as well as frozen benchmark/alias/final identities. It supplies fitted counts, never whole hidden donors. No final-slice, CASMI or confirmation metric was read.

Frozen final30 ranking inherits possible alias-negative exposure; each reading additionally reports the fixed 2,125-ID alias-clean subset. Generation is independent of that encoder. The 4,000-replicate intervals are descriptive and unadjusted for 15-arm selection. The harder synthetic proxy is not representative of all unknown natural products. No production or Kaggle change is implied; no public-board projection. The public noise floor is 0.03, and a smaller public-score change does not establish superiority.

Shared clean corpus fit: 97,742 unique structures; 2766.2 seconds elapsed. Control generation: 2700.2 seconds, with counts/reach reproduced for all 4,901 jobs. All workers ran on CPUs 6,7,8; no GPU or external compute job was used.

| Arm | Full-panel generation elapsed seconds |
|---|---:|
| matched_pairs | 1388.5 |
| context_completion | 10837.3 |
| motif_grammar | 3997.9 |

Context-completion elapsed time includes a 443.332-second manager scheduling pause, followed by resumption of the same processes. Per-query times spanning the pause also include elapsed waiting; these are not CPU-time measurements. See [runtime disclosure](runtime_notes.md).

The raw-search ceiling uses accumulated plus provisional current-parent SMILES counts before merging their overlap. It therefore can stop below 4,800 distinct SMILES; `search_saturated` does not imply that 4,800 distinct structures were searched. This is more conservative than the distinct-budget wording in the original decision. The implementation was retained for all three arms, without tuning. [Budget accounting](budget_accounting.json) reports early raw stops and new-key cap underfill; [pre-L2-read disclosure](raw_budget_accounting_note.json) preserves the distinction.


Preserved pre-read failures: [ID-comment preflight](training_preflight_failure.json) and [unsupported generic scaffold](training_scaffold_failure.json). The latter uses the declared coarse-context backoff; the 100k corpus was re-extracted under new pins without reusing failed-attempt checkpoints. Neither failure is counted as one of the three completed experiments; the 25k resource fallback was not invoked.

The external historical worktree disappeared during L1 generation. The [failed coverage stage](round10_disappearance_failure.json) and [path recovery](history_recovery_v1.json) are preserved. Only original-hash-verified private copies are read through the [read-only resolver](../../../rankers/dn15_learned/recovered.py); the generator/scorer source bytes, logical input pins and experimental settings were unchanged. Missing historical inputs were not silently replaced or reblessed.

The immutable decision retains the scout’s then-active worktree link. After manager integration, the shared literature record is [results/dn15/literature/README.md](../literature/README.md).
