# Baseline bundle evidence

The [publication record](publication.json) describes the actual local immutable bundle and its source/environment
identities. [published.json](published.json) resolves `champion-baseline`; update only its location/hash after a
verified local relocation. Bulk data remains private under `build/lab/`.

The publisher (`python -m labtools.bundles publish`) generated development and permitted training subsets, verified
legacy imports, composed frag2 source-fold features, and executed the benchmark visibility rules. All source bytes,
publisher implementation, binding inventory and publication environment were checked before and after construction.
The old and final bundle have exactly equal asset records; their publication metadata differs. This links the
champion agent's earlier bundle consumption to the final files without relabeling an older publication.

[Source bindings](source-bindings.json) are reviewed present-day byte pairs and retained historical scorer records.
They are not certificates of historical execution. Poolstruct's recorded MD5 lineage and exact column projection
were verified; historical fitted loss tables still carry the documented training-hygiene limitation.

[reuse.json](reuse.json) records a cold four-stage run, a fully reused warm run, and an ordering-parameter override
that executed only `predict_kept`. Replay with:

```sh
/path/to/main/.venv/bin/python results/stages/bundles/reuse_check.py --store /path/to/private/new-store
```

[Cross-worktree evidence](cross-worktree.json) hashes the champion agent's completed development run record. All
candidate feature blocks were consumed under their exact candidate-byte metadata. This evidence does not include
held-out metric reads or claim promotion. The champion experiment owns its scoring/training parity evidence.

Verification: `lab doctor --code-only`, `lab check`, and
`python -m pytest labtools/stage_tests labtools/bundle_tests -q`. Test counts and cohort/table sizes are in the
publication record. [Workflow and APIs](../../../docs/workflows/stage-bundles.md) include the import trust limits,
compact templates, override forms, artifact names, publication and relocation commands.
