# Workflows

Repeatable procedures belong here: setup, local experiments and verification. Each procedure should state which
inputs and environment it needs, where it writes, and how to check that it worked. Current package-specific commands
also live in the [package READMEs](../README.md#current-behavior-and-supporting-evidence).

| Document | Purpose and scope |
|---|---|
| [Operations](local-operations.md) | The machines (remote box, Modal, Kaggle), job memory sizes and download recipes. |
| [Pipeline stages](pipeline-stages.md) | What each stage needs, produces and costs, and which inputs are on the remote. |
| [Local experiments](experiments.md) | The versioned local scoring gate, isolated scorer workspaces, input manifests, environment setup and immutable artifact publication. |
| [Task queue and experiment history](task-queue.md) | Durable backlog, exclusive claims, staged startup, completion receipts, search and recovery across local worktrees. |
| [Adaptive experiment rounds](experiment-rounds.md) | Round reflections, bounded discovery before candidate selection, and retrieval of findings by mechanism and scope. |
| [Reusable experiment stages](stages.md) | Plan and execute a dependency graph using immutable candidate, feature, model and prediction artifacts across experiments. |
| [Pipeline timings](pipeline-timings.md) | Measured per-stage execution, planning and cache-reuse costs, with workload sizes and reproducible evidence. |
| [Champion stages](champion-stages.md) | Reproduce the actual champion's development comparison and explicit grouped training recipe. |
| [Baseline artifact bundles](stage-bundles.md) | Verify existing artifacts, publish a local bundle and override individual stages. |
| [Reusable molecular computations](stage-representations.md) | Reuse compatible fingerprints, numerical embedding batches and GLACIER simulations. |
| [Cloud bootstrap](cloud_bootstrap.md) | Setting up a fresh machine from the Modal volume, Kaggle and COCONUT, and the verification gate; verified on the remote box on 5 November 2026. |

Where work runs and what gates a push are in [POLICY.md](../../POLICY.md).

[Knowledge map](../README.md)
