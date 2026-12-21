# Manager updates

Initial brief is current. Literature scout report will arrive in its assigned worktree.

## Literature available before candidate selection

Read `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` now. It provides the primary-source 5-by-3 mechanism table and current checkpoint corrections. No current external checkpoint is yet verified against our local exclusions. Your three mechanism choices remain delegated within your family; record any change from the proposed table and why.

## Historical bottleneck and timestamps (2026-11-07T15:11:30.016810+00:00)

Existing evidence in `results/rankers/class3/README.md` lines 177–204 says the harder proxy includes bile-acid esters/amides with combinatorial alcohol/amine partners, with tier1 siblings hidden. This is aggregate prior evidence, not permission to use answer structures or forbidden siblings. Recombining permitted fragments may test the missing-partner mechanism; report natural-product A/B separately and do not equate this synthetic proxy with the hidden test. Use the actual UTC clock (`date -u`) for preregistration timestamps, not estimated times; some initial STATUS entries are ahead of current clock.

## Historical encoder caveat discovered by search worker

`results/benchmark/hygiene/README.md` lines287–298 records possible final30 benchmark-alias hard-negative exposure. Keep generation independent of that encoder unless explicitly audited. If reusing final30 for frozen ranking, retain full-panel descriptive results but qualify the inherited exposure; additionally report the paired ranking/cost subset on `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt` before any leakage-clean claim. The audit JSON beside it conservatively excludes all DEV IDs with any alias in tier A (not just sampled negatives). This is a model-provenance subset, chosen before new comparative readings, not metric selection. Missing-feature alternative scorers should document their calibration limitations. Reusing historical baseline predictions alone does not remove their inherited exposure.

## Training parser failure reviewed

The primary100000 startup KeyError is a comment line in final_slice_t1.txt. Treat as input-parser plumbing: use the repository ID loader or skip blank/comment lines, preserve failed log, and rerun the unchanged 100k corpus. This does not justify the smaller-corpus resource fallback. No comparative candidate result has been produced.

## Deterministic scaffold exception

Reviewed primary100000_retry1: failure is MakeScaffoldGeneric converting a hypervalent scaffold atom into invalid carbon, not resource exhaustion. Preserve the failure and add a targeted unsupported-scaffold handling test. Prefer rejecting/counting unsupported pair masks (retaining valid single-mask examples) or a clearly recorded pre-read representation correction over reducing corpus size; first25k can encounter the same input. Do not silently hash-bless old extraction outputs after code changes. No comparative metric has been read, so a dated implementation correction is possible.

## Continuation review (2026-11-07)

Reviewed `bdfe379`: the declared coarse-context backoff plus actual iron-complex regression test and counted unavailable contexts address the deterministic exception. Keep the unchanged 100k run and preserved failures. On final documentation cleanup, the scout link in DECISIONS is an external-worktree relative path; preserve the immutable decision and explain/use the integrated `results/dn15/literature/README.md` path in the final README instead.
