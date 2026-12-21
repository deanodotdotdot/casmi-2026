# stage-representations

## Hypothesis

Separate molecular artifacts can reuse expensive compatible computations across candidate lists while retaining exact scorer results.

## Outcome

Implemented provenance-bound stores and connected GLACIER, MIST fingerprint, ranker fingerprint and original-batch ranker embedding consumers. Real GLACIER arrays and scored features match direct computation exactly, including the graph scorer. Warm runs compute zero entries; a nine-simulation extension computes only its one missing simulation. A changed two-candidate graph reused both simulations and matched direct scoring exactly. Fingerprint extension reused 32 and computed one.

Neural ranker embeddings require explicit numerical batch identity: only 7/32 rows survived a singleton-batch substitution bit-for-bit after float16 rounding. Original-batch artifact vectors and scores match exactly; extension computes the added batch. Legacy caches without verified model/source/runtime lineage are refused. Serving modules, model versions and evaluation policy are unchanged.

## Evidence

- Implementation: this commit, dependent only on the manager's score hook (`fd910aa`, locally cherry-picked as `b8f4d43`).
- `results/stages/representations/production-demo-v3.json`: actual checkpoints, input/artifact hashes, exact equality and cold/warm/partial counts.
- `results/stages/representations/verification.json`: complete numerical runtime, full/subset graph manifests, exact scorer equality and tests. SHA256: ef70b3001f51746aed85570d2025d69dffbe78c594dad4cd0125d0a62f9e0ede.
- Doctor code-only: 37 passed with the expected existing serving-code pin warning; `lab check`: 10 passed. Representation plus existing stage tests: 23 passed; final representation tests: 9 passed.
- No full-corpus cold run, metric evaluation, final-slice read, upload or promotion. The executable default consumes the verified champion bundle's development population excluding final IDs; integration validates its bundle wrapper.

## Revisit when

A changed checkpoint, implementation, numerical runtime or original embedding batch requires new objects. Revisit singleton embedding reuse only after a method change is separately evaluated; add legacy import only when complete independently verifiable lineage exists. Large bundles may need a streaming representation before whole-corpus deployment.
