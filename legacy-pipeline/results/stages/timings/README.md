# Pipeline timing evidence — 5 November 2026

Read the [pipeline timings document](../../../docs/workflows/pipeline-timings.md) for the measured costs and scope.
This work changes no serving, training, stage-runner, champion or evaluation implementation. Full training was
intentionally left unmeasured. All observed evaluation/scorer data is permitted development data.

| Evidence | Contents |
|---|---|
| [inference.json](inference.json) | Full champion self-comparison: one empty-store run and three cached reruns, every node, worker timing, planning and memory observations. |
| [scorers.json](scorers.json) | Actual four-scorer computation on 20 development molecules across ordinary/kept/resampled tables, plus reference parity and cached reruns. |
| [representations.json](representations.json) | GLACIER request extraction, simulation production and score consumption with an empty molecular store, then completed-stage reuse. |
| [molecular-reuse.json](molecular-reuse.json) | Another empty stage store using existing molecular objects; all workers execute, no simulations recompute. |
| [selection.json](selection.json) | Outcome-independent sample selection, policy/bundle hashes and graph hashes. |
| [verification.json](verification.json) | Timing-record integrity checks, population sizes, exact feature parity and molecular work counts. |

The serving/lab implementation is the one integrated at `3877bf6`. Each timing report records its repository
revision, harness SHA256, environment, hardware, experiment hash, run hash, stage keys and artifact-manifest hashes.
The initial full-comparison harness is preserved at `74c2d80`; `36efeae` adds the explicit molecular-store option.
The corrected sample builder is at `bf5bfcb`. Its scorer graph is byte-identical to the graph used for the scorer
measurement. A draft representation graph failed contract validation before any stage ran; that failed attempt
was retained privately and is not a timing observation in these reports.

`measure.py` wraps the parent runner's existing planning/locking/worker call sites with timers. Workers execute
unchanged. It records total pipeline wall time, graph resolution time within planning, each stage's lock scope,
worker-only wall time and original artifact duration separately. A one-second sampler observes the runner and its
descendants; it neither imposes resource limits nor terminates processes. OS caches and other desktop activity are
not controlled. Detailed resource samples and logs remain in the private workspace; peak values and sample gaps
are in the committed reports. Every run used a private empty stage store initially; shared input files were read-only.

## Replay

Use a fresh active worktree and the interpreter selected by `lab bootstrap`. Substitute that interpreter for
`/path/to/python` and your read-only input checkout for `/path/to/main`. Workspace directories below must not exist.
These commands perform no training. The full-comparison experiment pins the local baseline bundle; validate that
the recorded bundle exists before replaying it elsewhere.

```sh
/path/to/python results/stages/timings/measure.py \
  --experiment experiments/pipeline-timings.json --input-root /path/to/main \
  --workspace build/lab/timing-inference --warm-runs 3

/path/to/python results/stages/timings/prepare.py \
  --workspace build/lab/timing-inputs-v2 --per-group 10
/path/to/python results/stages/timings/measure.py \
  --experiment build/lab/timing-inputs-v2/scorers.json --input-root /path/to/main \
  --workspace build/lab/timing-scorers --warm-runs 3

/path/to/python results/stages/timings/measure.py \
  --experiment build/lab/timing-inputs-v2/representations.json --input-root /path/to/main \
  --workspace build/lab/timing-representations-v2 --warm-runs 3
/path/to/python results/stages/timings/measure.py \
  --experiment build/lab/timing-inputs-v2/representations.json --input-root /path/to/main \
  --workspace build/lab/timing-molecular-reuse --warm-runs 0 \
  --representation-store build/lab/timing-representations-v2/molecular-store

/path/to/python results/stages/timings/collect.py \
  --runs build/lab --output build/lab/new-timing-evidence
```

Run the benchmarks sequentially to keep their workloads from competing. `caffeinate -i` can prevent idle sleep
but cannot prevent closed-lid sleep; inspect recorded timestamp/sample gaps. The collector checks completion,
manifest hashes, cold/warm worker behavior, exact numerical equality, object reuse counts and accounting before
writing its new evidence files. It refuses to overwrite existing evidence.

Cached graph hits remain different from warm serving inference. Sample feature times include fixed initialization
costs and do not justify linear extrapolation to the full development population. The full training row remains
a placeholder in the document; no reduced-round training time is substituted for it.
