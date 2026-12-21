# Historical path disappearance

Recorded 2026-11-07, before any new arm comparative reading. The manager reported
the disappearance of `/home/dean/mass-spec-c3-round10` around 16:41 UTC. Our active
Q1 producer uses already-prepared private input and baseline checkpoints, so it
continues unchanged. The active control identity evaluator loaded its historical
tables before the disappearance. Its chained score-read command still names the
original path; preserve any resulting failure before retrying.

[The dependency audit](dependency_disappearance_1.json) records nine vanished
pinned files. Eight mirror copies match the original hashes exactly. At this
recording, `probabilities.parquet` remains unavailable; score parity and all arm
scoring must wait for its exact recovery. No substitute baseline is permitted.

[recover.py](../../../rankers/dn15_search/recover.py) provides a separate stage
wrapper. It verifies every original input/result/exclusion hash before assigning
the recovered directory to the scorer's historical paths. The scorer, generation
inputs, live `run.py`/`search.py`, numerical settings, models and budgets remain
unchanged. Verification resolves vanished input paths to the same checked mirror.
Each executed wrapper stage writes a new immutable path-recovery receipt.

Commands after exact recovery, with the prescribed interpreter and input root:

```sh
python -I rankers/dn15_search/recover.py read --arm mass_feasible
python -I rankers/dn15_search/recover.py rank --arm posterior_annealing
python -I rankers/dn15_search/recover.py read --arm posterior_annealing
python -I rankers/dn15_search/recover.py verify
```

Q2/Q3 use the same wrapper for their scoring stages. Generation and saved-identity
coverage reads use their existing private paths. Tests verify exact recovery,
rejection of missing/mismatched bytes, and refusal to bypass a corrupt original.
