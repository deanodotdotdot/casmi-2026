# Pipeline timings

Measured on 5 November 2026 on the local Apple M4 Max (16 CPU cores, 48 GiB RAM), using Python 3.12.9 and the locked
repository environment. These are experiment-turnaround measurements for the current staged champion workflow.

The complete development comparison took **101.03 seconds with an empty artifact store**, then **7.29 seconds
median on three cached reruns** (range 7.16–7.47 seconds). A cached run still spends **4.48 seconds planning and
verifying input/artifact hashes**. The default graph imports already-computed feature tables and the exported
model; this is not the time to regenerate all features or train a model.

Machine-readable measurements, source/input hashes and the replay scripts live under
[`results/stages/timings/`](../../results/stages/timings/README.md). The artifact stores used for these measurements
were separate private stores; existing shared artifacts were preserved. Normal experiments inherit the stores in
their assignment as described in [the stage workflow](stages.md).

## Full development comparison

The pinned champion and its baseline are identical in this measurement. The graph has 37 nodes but only 21 unique
computations: 16 baseline nodes already reuse identical artifacts during the first run. Cached reruns reuse all 37.
The comparison completes and correctly fails promotion because the required improvement is strictly positive.
This is timing evidence, not a new model-selection result.

The evaluation population contains 1,619 eligible development molecules. Ordinary input contains 3,135,032 candidate
rows across the graph's conditions; prediction emits 2,351,664 rows after population filtering. Kept and resampled
inputs each contain 68,487 rows, and their prediction artifacts each contain 64,996 rows. The evaluator subsequently
selects its declared groups. Final-slice IDs are excluded before prediction and evaluation.

| Operation | Empty artifact store | Cached median |
|---|---:|---:|
| Planning, including graph expansion, bundle checks and artifact verification | 4.10 s | 4.48 s |
| Ordinary prediction/reranking | 36.33 s | 0.036 s |
| Kept prediction/reranking | 8.23 s | 0.023 s |
| Resampled prediction/reranking | 8.37 s | 0.023 s |
| Paired development evaluation | 21.22 s | 0.025 s |
| Complete pipeline, including every snapshot and final verification | **101.03 s** | **7.29 s** |

The last row is the measured whole run; it is not the sum of just the selected rows above. The peak sampled sum of
runner/worker RSS during the cold run was 10.18 GiB. Shared pages can be counted more than once; this is an observed
process-tree footprint, not a memory limit.

## Every node in the full comparison

Times are seconds. The cached column is the median of three runs. Rows marked `reuse` in the first run share the
same computation identity with an earlier node; they did not execute a second worker. `features_*` rows here are
**imports**, not scorer computations. Snapshot stages include copying and verifying their declared outputs.

| Stage | Empty-store run | Cached median | First-run action |
|---|---:|---:|---|
| `policy` | 1.980 | 0.087 | execute |
| `candidates_ordinary` | 1.603 | 0.109 | execute |
| `model` | 1.071 | 0.023 | execute |
| `features_frag2_ordinary` | 1.450 | 0.088 | execute |
| `features_glacier_ordinary` | 1.185 | 0.047 | execute |
| `features_analogue_ordinary` | 1.293 | 0.070 | execute |
| `features_poolstruct_ordinary` | 1.308 | 0.070 | execute |
| `candidate_ordinary` | 36.333 | 0.036 | execute |
| `baseline_model` | 0.023 | 0.023 | reuse |
| `baseline_features_frag2_ordinary` | 0.086 | 0.087 | reuse |
| `baseline_features_glacier_ordinary` | 0.045 | 0.046 | reuse |
| `baseline_features_analogue_ordinary` | 0.067 | 0.069 | reuse |
| `baseline_features_poolstruct_ordinary` | 0.068 | 0.068 | reuse |
| `baseline_ordinary` | 0.036 | 0.036 | reuse |
| `candidates_kept` | 1.173 | 0.025 | execute |
| `features_frag2_kept` | 1.088 | 0.025 | execute |
| `features_glacier_kept` | 1.066 | 0.024 | execute |
| `features_analogue_kept` | 1.060 | 0.025 | execute |
| `features_poolstruct_kept` | 1.062 | 0.025 | execute |
| `candidate_kept` | 8.233 | 0.023 | execute |
| `baseline_features_frag2_kept` | 0.024 | 0.024 | reuse |
| `baseline_features_glacier_kept` | 0.023 | 0.023 | reuse |
| `baseline_features_analogue_kept` | 0.024 | 0.024 | reuse |
| `baseline_features_poolstruct_kept` | 0.024 | 0.024 | reuse |
| `baseline_kept` | 0.022 | 0.024 | reuse |
| `candidates_resampled` | 1.092 | 0.027 | execute |
| `features_frag2_resampled` | 1.062 | 0.025 | execute |
| `features_glacier_resampled` | 1.062 | 0.024 | execute |
| `features_analogue_resampled` | 1.121 | 0.024 | execute |
| `features_poolstruct_resampled` | 1.069 | 0.023 | execute |
| `candidate_resampled` | 8.369 | 0.023 | execute |
| `baseline_features_frag2_resampled` | 0.026 | 0.025 | reuse |
| `baseline_features_glacier_resampled` | 0.024 | 0.024 | reuse |
| `baseline_features_analogue_resampled` | 0.024 | 0.024 | reuse |
| `baseline_features_poolstruct_resampled` | 0.026 | 0.024 | reuse |
| `baseline_resampled` | 0.023 | 0.022 | reuse |
| `evaluate` | 21.221 | 0.025 | execute |

## Actual feature computation

The scorer benchmark uses a fixed, outcome-independent sample: the first ten eligible class2 would-be-A molecules
and first ten would-be-B molecules in lexicographic order. It keeps complete candidate groups for those molecules
in ordinary, kept and resampled tables. All four real scorers use their normal producer paths and pinned assets,
with producer setting `processes=4`; GLACIER uses its canonical four Torch threads and first-100 scope. Each cold
scorer has a private cache, with no existing simulation cache mounted.

The ordinary sample has 29,135 rows; kept and resampled each have 2,527. All twelve scorer/variant outputs exactly
matched their pinned reference feature values, including NaNs. Durations below include worker startup, input
loading, computation, output validation and publication.

| Scorer | Ordinary | Kept | Resampled |
|---|---:|---:|---:|
| `frag2` | 5.55 s | 4.74 s | 4.69 s |
| `glacier` | 43.70 s | 25.47 s | 25.54 s |
| `analogue` | 31.98 s | 24.98 s | 23.70 s |
| `poolstruct` | 5.68 s | 5.22 s | 5.15 s |

The complete sample/parity graph took 246.30 seconds cold and 7.51 seconds cached (three-run median, range
7.42–7.72 seconds). That total also includes importing the reference tables and comparing values. Its cold peak
sampled process-tree RSS was 16.09 GiB. Full-size feature recomputation is not measured by this table.

These are **sample timings**, not full-development feature rebuild times. In particular, do not multiply them by
1,619/20: fixed loading costs, candidate overlap, query spectra and available molecular artifacts change the scaling.

## Molecular representations

The GLACIER representation benchmark uses the same 20-query ordinary sample and 29,135 candidate rows. It produces
2,413 distinct `(SMILES, adduct, energy)` simulation requests. The second measurement starts with another empty
**stage** store but points at the first measurement's populated **molecular** store, so every stage worker runs again.

| Step | Cold molecular store | Existing molecular objects | Completed-stage cache hit |
|---|---:|---:|---:|
| Extract simulation requests | 5.12 s | 5.44 s | 0.021 s |
| Produce/assemble simulations | 41.78 s | 3.90 s | 0.029 s |
| Score features using representations | 8.26 s | 8.22 s | 0.021 s |
| Complete graph, including input snapshots and verification | 65.14 s | 28.45 s | 3.68 s |

The cold run computed all 2,413 requests; the molecular-cache run computed zero and reused all 2,413. Their
representation artifacts were byte-identical, and their feature values exactly matched direct GLACIER scoring.
Completed-stage cache hits are medians of three runs; the warm graph ranged from 3.58 to 3.76 seconds.

This demonstrates reuse within a stage, separately from skipping a whole completed stage. The whole-graph times
include setup/snapshots, so the 28.45-second run is not a 28.45-second simulation computation. Different candidate
populations may reuse only some objects; the overlap determines how many simulations remain. These measurements
cover GLACIER representations; the fingerprint/embedding alternatives and full-population feature regeneration
are not timed here.

## Training and unmigrated work

| Step | Runtime | Status |
|---|---|---|
| Full champion training: grouped CV, inner round selection and final refit | **Not measured** | Placeholder for a future dedicated measurement; no full training run was performed for this document. |
| Raw-data preparation and candidate generation | **Not measured here** | The current graph imports existing candidates. These operations do not yet have equivalent staged producers. |

## How the measurements work

- **Cold means an empty artifact store.** The OS filesystem cache is not flushed. Bundle inputs and model assets
  already exist locally; downloads and initial bundle publication are excluded.
- **Total time** measures `engine.execute`, including planning, source/input hashing, all workers, validation and
  publication. Python startup, benchmark graph preparation and post-run summary collection are outside that timer.
- **Stage time** spans its artifact lock, including any wait, worker execution, validation and publication. For a
  cache hit it measures verification/reuse; it does not claim that the scorer itself executed in milliseconds.
- Raw records also contain worker-only wall time and the original artifact's recorded duration. The original
  duration is never substituted for the cost of a cached run.
- The cold measurements are single observations. Cached measurements report three reruns. This is a working
  desktop, not an isolated benchmark host; results can change with other workloads, thermal state and data sizes.
- Memory is sampled once per second from the runner and its descendants. Sample gaps and start/end timestamps are
  retained to make interruptions visible. No resource limits or process-killing rules were introduced.

Use the replay commands in the [evidence README](../../results/stages/timings/README.md) after changes to the
hardware, data, stage implementations or runtime settings. Do not use this document as a serving-inference benchmark.
