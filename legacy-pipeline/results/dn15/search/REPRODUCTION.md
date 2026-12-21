# Reproduction and evidence boundaries

This lane uses the interpreter `/home/dean/mass-spec/.venv/bin/python`,
`MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`, and CPU affinity 12,13,14. Run data
scripts with `-I`. Keep three-worker pools sequential and retain the frozen torch
numerical pin of four. No GPU, external model weights or representation training
is needed.

The scientific protocol is [DECISIONS.md](DECISIONS.md). Its timestamp and input
hash are pinned in [panel.json](panel.json). The panel separates private
`build/dn15_search/generation_inputs.json.gz` from `evaluation_only.parquet`.
Only the latter contains answers and evaluation groups. The generator receives
opaque IDs, mass, permitted ordered references and their spectrum similarities.

The original round10 directory disappeared during execution. The manager recovered
identical bytes into `/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10`.
[recovery_verified_1.json](recovery_verified_1.json) checks all 18 original pins;
the stage-specific path-recovery receipts check them again. The original failures
remain recorded. Do not recreate the original shared path or replace a missing
input with a new fit. `recover.py` resolves paths for scoring and final verification;
it does not change the frozen generator or the original preparation program.

The stage commands, after preparation and full control reproduction, are:

```sh
# Q1 uses the original executor.
python -I rankers/dn15_search/run.py generate --arm posterior_annealing

# Q2 and Q3 use the separately pinned exact-input reuse wrapper, one at a time.
python -I rankers/dn15_search/execute_cached.py --arm population_crossover
python -I rankers/dn15_search/execute_cached.py --arm disagreement_particles

# For each arm, after its generation completes, with ARM set to that arm:
python -I rankers/dn15_search/evaluate.py --arm "$ARM"
python -I rankers/dn15_search/recover.py rank --arm "$ARM"
python -I rankers/dn15_search/recover.py read --arm "$ARM"
python -I rankers/dn15_search/report.py report --arm "$ARM"

# After all three reports and their producer sources are committed:
python -I rankers/dn15_search/recover.py verify
```

Here `python` means the prescribed interpreter, with the input-root environment
set. These are stage references, not commands to overwrite this completed run:
the programs refuse completed evidence paths. Re-execution requires a separate
private output namespace and the original pinned inputs. Large candidate archives
and feature caches stay private under `build/dn15_search`; they are not committed.
The concise paired CSVs, manifests and reports are the committed evidence.

Q2/Q3 reuse is permitted only for byte-identical ordered generator inputs and
baseline records with the same ID/RNG/arm/settings. Execution manifests distinguish
physical jobs and logical reuses; reused checkpoints retain the logical proposal
budget and record zero additional compute seconds. There is no metric-dependent
early stopping, budget transfer or candidate tuning between arms.

The scorer uses defined spectrum/analogue and fragment features with unavailable
features explicitly missing. Its missing-value behavior is an uncalibrated test
on new stochastic structures. Historical baseline probabilities retain their
documented encoder exposure caveat. The conservative alias-screen subset does not
establish universal training cleanliness. Coverage and score conclusions must be
read separately, with the full-panel and A/B/hard paired results.

Source verification checks real runtime pins against current bytes and immutable
Git ancestors. Q1 lacks a report-runtime pin: its first co-committed report source
is archival evidence only. No pin is invented retrospectively. Full mutation
traces were not retained; source/input/RNG pins, pure-function replay and actual
mechanism counters define the available provenance scope.
