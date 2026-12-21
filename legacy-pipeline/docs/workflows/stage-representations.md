# Reusable molecular representations

This workflow follows [POLICY.md](../../POLICY.md) and extends
[experiment stages](stages.md). Molecular work has a separate identity from candidate
lists and scored feature tables. A changed list still recomputes ranks, gaps, scope,
and other candidate-dependent features; compatible molecule computations are reused.

`labtools.representations.stage:run` produces `molecular-representations/v1` artifacts.
Its inputs are an explicit request table, model checkpoint where applicable, and
optional compatible `prior` artifact. `parameters.kind` selects the implementation:

| Kind | Request table columns | Other inputs | Reuse unit |
|---|---|---|---|
| `glacier` | `smiles`, `adduct`, `energy` | `checkpoint` | Exact input SMILES/adduct/energy |
| `mist-fingerprints` | `smiles` | None | Exact input SMILES |
| `ranker-fingerprints` | `smiles` | None | Exact input SMILES |
| `ranker-embeddings` | `batch`, `position`, `smiles` | `checkpoint`, `fingerprints` | Complete ordered numerical batch |

SMILES strings are preserved exactly. Equivalent strings are conservatively distinct
requests. NaN/null and the scorer's `-1` unknown-energy sentinel map to one explicit
unknown-energy request; other energies must be finite and nonnegative. GLACIER uses
the existing simulator, trained proton/sodium adducts, QTOF, batch size one, four CPU
threads, and the scorer's strongest 256 peaks in float64. Invalid molecules retain
an explicit `None` result so warm runs do not retry known failures.

Each recipe binds checkpoint SHA-256, implementation hashes, representation settings,
package versions, host/platform, numerical environment and Torch configuration.
Molecule requests and numerical batches enter the per-item identity. Candidate keys,
list order outside a numerical embedding batch, scope, score outputs, cache locations,
owners and experiment names do not. Fingerprints correctly have no model dependency.
The implementation closure currently conservatively includes all representation adapter
source, so changing an adapter may invalidate additional kinds safely.

Graph runs inherit a writable molecular store from the assignment, otherwise the primary
checkout's `build/lab/representation-objects`; `--representation-store` overrides it.
An optional `parameters.object_store` takes precedence for a particular producer.
A relative locator resolves under the producer checkout. Writes under another checkout's
input root are allowed only at the exact molecular-store location declared in the run;
other input paths remain read-only. Direct producer calls without a configured store retain
their private-workspace default. The outer
stage recipe currently includes the locator parameter, but moving it never changes a
molecular object's identity. A compatible explicit `prior` input provides reuse
without access to the original mutable store.

Objects have per-item publication locks, atomic writes, payload hashes, and read-only
files. Corruption raises an error and is never overwritten. Artifact JSON encodes NumPy
arrays as dtype, shape and exact bytes; no pickle is read. Outputs contain the requested
entries only, in stable identity order, so warm/cold artifacts have identical bytes.
`representation-work.json` in the stage workspace records computed/reused/prior work
counts separately from the numerical artifact. Embedding counts mean batches.

## Graph and scorer consumption

`labtools.representations.stage:requests` derives a request table from explicit
`candidates`, `structures`, and, for GLACIER, cleaned `queries`. It invokes the existing
GLACIER composition, scope and spectrum rules with `parameters.top_positions`; this
must equal the consumer's `extra.glacier_top_positions`. Its output is named `requests`
with contract `representation-requests/v1`. Fingerprint requests select the candidate
SMILES. Embedding requests always need explicit numerical batch membership.

The executable [experiment](../../experiments/stage-representations.json) connects
request extraction, representation production, and the real GLACIER score producer.
It requires the verified `champion-baseline` bundle described in the
[bundle workflow](stage-bundles.md). The candidate and query edges use its ordinary
development population with the final slice removed. Structures and the checkpoint
remain explicit read-only `--input-root` files. Use `lab plan` before running it: this
is the full permitted development population, not the tiny consistency demonstration
described below.

The central connection is:

```json
{
  "simulations": {
    "producer": "labtools.representations.stage:run",
    "parameters": {"kind": "glacier"},
    "inputs": {
      "requests": {"stage": "requests", "output": "requests", "contract": "representation-requests/v1"},
      "checkpoint": {"file": "build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt", "contract": "checkpoint/v1"}
    },
    "outputs": {"representations": {"path": "simulations.json", "contract": "molecular-representations/v1"}}
  }
}
```

The `score` producer accepts `parameters.representations: {"glacier": "simulations"}`,
where `simulations` names an input artifact alias. Its checkpoint remains an explicit
asset mounted at `build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt`. The binding
verifies that checkpoint and the current representation recipe, supplies simulations
to the existing `GlacierScorer.score`, and avoids legacy shards entirely. It never
computes missing representations implicitly. Missing coverage raises an error directing
the caller to extend the representation stage. The ordinary scorer comparison and
candidate-dependent columns are unchanged. `{"mist-fingerprints": "fingerprints"}`
similarly supplies the real MIST scorer's molecular fingerprint/formula calculation.

## Neural embedding batch identity

Ranker embeddings are not safely independent of their numerical batch. The real
final30B75 checkpoint audit found only 7 of 32 rows bit-identical after float16
rounding when replacing the original batch with singleton batches: 46 elements
changed, with maximum absolute difference `6.103515625e-05`
([evidence](../../results/stages/representations/production-demo-v3.json)).

Therefore an embedding request contains its complete ordered original batch, up to
4096 rows, with zero-based contiguous positions. Batch labels are not numerical
identity; ordered SMILES are. Valid fingerprints enter the existing
`ranker.embed.embed_structures` implementation, and its output retains the existing
float16 storage rounding. Candidate subsets can use any positions from the original
artifact. Appending a separate numerical batch computes that batch only. Changing the
membership/order of an original batch is a different computation and invalidates it;
the tool does not promise missing-individual-only neural recomputation.

`fingerprint_set(artifact, key_to_exact_smiles)` supplies the existing `FingerprintSet`.
`bind_ranker(ranker, embeddings=..., checkpoint=..., batches=[{"keys": [...],
"smiles": [...]}], fingerprints=...)` verifies the active structure weights, installs
the existing `PoolEmbeddings` interface, and supplies the ranker's fingerprint and
embedding methods. Its existing `vectors` and `scores` methods consume the artifacts.
Alias keys do not change the molecule identity; conflicting mappings are rejected.

For a graph consumer, `labtools.representations.similarity:run` accepts `candidates`,
`embeddings`, `checkpoint`, `batches` (batch/position/candidate_key/smiles), and `queries`
(molecule_id/vector, float32). Query Parquet metadata must contain
`lab.checkpoint_sha256`. It uses the existing `RankerScorer.scores` arithmetic and
emits `features/v1` with `representation_cos` and exact candidate provenance. This
explicit one-vector-per-query adapter does not replace the ranker's spectrum
aggregation or candidate generation policy.

## Legacy audit and limits

The legacy GLACIER shards contain SMILES/adduct/energy and spectra but no model,
implementation or runtime proof. They are refused as representation artifacts.
Legacy ranker fingerprint caches use molecule keys and do not bind the current SMILES
or implementation. Existing pool embeddings verify structure weight digests, but
their metadata does not establish the full source/runtime/batch lineage required here.
There is no automatic importer that blesses these caches. Recompute via this producer,
or implement a separately reviewed importer with verifiable complete lineage.

Serving modules and model versions are unchanged. These adapters apply to explicit
lab consumers, not automatically to Kaggle serving. This revision supports local CPU
runtime identity only. GPU/cross-host equivalence and provenance-certified legacy
imports remain separate work. Bundle decoding currently holds the requested artifact
in memory; large populations can be split into explicit stages. The tiny measured
demo does not establish a full-corpus cold runtime or a promotion score.

## Verification

```sh
/path/to/main/.venv/bin/python -m pytest labtools/representation_tests -q
/path/to/main/.venv/bin/python -m labtools.representations.demo \
  --input-root /path/to/main \
  --fixtures /path/to/ordinary-query-structure-fixture \
  --workspace build/lab/stage-representations/new-demo \
  --evidence results/stages/representations/new-demo.json
```

Fixtures contain `ordinary.parquet`, `queries.parquet`, and `structures.parquet` from
a permitted development consistency sample; the demo reads no answer columns. The
committed production evidence uses the champion agent's ordinary development fixture,
three real candidate structures, their measured query, nine real GLACIER simulations
covering both trained adducts and unknown energy, and the real final30B75 ranker on
33 ordinary pool structures. It verifies exact arrays, exact scored GLACIER features
(including the graph score adapter), and exact ranker vectors at original batch
membership. Synthetic query-vector probes check the ranker score arithmetic.

The tests cover cold/warm bytes, overlap counts, invalid molecules, changed SMILES,
model/runtime/implementation invalidation, concurrent publication, corrupt objects,
missing consumer coverage, graph request-to-score consumption, numerical batch order,
and read-only shared inputs. [Results](../../results/stages/representations/production-demo-v3.json)
record the actual checkpoint, input and artifact hashes and the work counts.
