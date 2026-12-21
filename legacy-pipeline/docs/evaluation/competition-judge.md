# Raw-spectrum competition judge and development panels

`lab competition` measures final ranked SMILES on a frozen population. It accepts
different retrieval scopes, candidate pools and generation architectures: neither
the denominator nor the answers come from a method's retrieved candidate table.
Missing rows in an otherwise valid submission score zero. Empty or malformed
submissions fail the organizer's format rules. `lab evaluate` and the existing
`predict`/`evaluate` stages remain the faster fixed-candidate development screen;
their class3 rejection is intentional and unchanged.

This interface does not replace the current promotion policy, change the champion,
authorize final-slice/CASMI reads, or authorize a submission. Scientific readiness
and execution correctness are separate fields. Legacy model training exposure remains unknown. Optional frozen source/family
membership, actual-training receipts and truth-free traces are documented in
[competition-lineage.md](competition-lineage.md); these contracts do not by
themselves certify clean generalization.

## Contracts and trust boundary

Each case has a unique `case_id`, an underlying molecule `population_unit`, and an
opaque serving/view identity. A molecule may occur under several conditions, but
those observations are dependent: downstream uncertainty must cluster repeated
cases by molecule and, when known, family. Spectra are never independent score units.

| Contract | Payload and visibility |
|---|---|
| `competition-enrollment/v1` | Judge-only accepted structures, development membership, raw acquisition ordinals and source hashes |
| `competition-serving/v1` | Raw query spectra with label-free columns, physical permitted library and pool, permitted analogue fingerprints; no answers, removed keys, condition name or true novelty labels |
| `competition-judge/v1` | Complete ordered population and answers, source/alias removal receipts, condition, panel kind and evidence limitations |
| `competition-prediction/v1` | Complete submitted ranked SMILES, view and population identity, method/model/source/runtime hashes, private-cache dependency identity and timing |
| `competition-evaluation/v1` | Both exact lists, paired per-molecule ranks, misses, bootstrap/settings, provenance and scientific limitations |

Every bundle has a sealed `manifest.json` covering all its files. Verification
rejects changed, missing, extra or symlinked payload files. Existing completed
outputs are never overwritten. Failure leaves an unsealed/incomplete directory;
retry in a new private directory. Bundle payload paths are relative and can be
relocated, but identities retain the original declared source/model paths and
byte hashes as provenance. They are content identities, not digital signatures.

The audited adapter runs `predict.run.predict` in a fresh process with a private
input root. It uses both `load_views` and, for extra scorers, `scorer_rows` on raw
queries with `cleaned=False`. It rebuilds tier-A embeddings and analogue structure
fingerprints exclusively from permitted structures. Counts come from the filtered
pool. All declared side-pool structures go through the same exact-identity mask;
a tier-C method's original table path is replaced with the permitted C rows.
GLACIER/ranker checkpoints, shipped JSON models, source code, runtime versions,
and installed RDKit NP/SA prior assets are hashed. Caches are fresh for the view
and method; source and external inputs are checked again after execution.

This is an audited data-access contract, not an adversarial OS sandbox. Additional
scorers, alternate ranker lookup blocks, model adjustments or lookup overrides
need an explicit adapter audit before admission. The existing champion's
frag2/GLACIER/analogue/poolstruct and class3 generator are supported. Other
architectures can implement the same sealed prediction contract. An imported CSV
is explicitly marked `raw_serving_verified=false`; sealing it does not certify
its input visibility or training hygiene. The judge propagates that distinction.

## Metric provenance

The authoritative new metric uses the audited pure scoring functions from
[Kaggle Competition Metrics' CASMI MRR notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank).
The exact notebook and code-cell hashes, publisher, retrieval date and extraction
AST digest are pinned in
[`organizer_source.json`](../../benchmark/competition/organizer_source.json).
The indexed page reported version 14; the downloaded metadata has no version, so
the byte hashes are authoritative. The Apache-2.0 attribution, notice and license
are retained beside the extracted functions. The installer, subprocess/OS imports
and other notebook code are excluded. RDKit 2026.03.3 is required locally.

Differential fixtures compare the per-molecule rank adapter against the pinned
organizer `score` function, including rank 25, invalid guesses retaining slots,
duplicates, tautomers, stereo/tautomer interaction, protomers, multiple accepted
answers, malformed submissions, missing/unknown IDs and InChI failures. The
extracted function ASTs are checked against their upstream digest. This is
fixture-based differential evidence, not exhaustive equivalence for every input.

The organizer differs from the historical local scorer in failure fallback,
wildcard heavy-atom accounting and solution-answer syntax. The new adapter uses
the organizer's separate accepted key/composition sets and explicitly converts
internal semicolon-separated answers to the organizer's comma-separated solution
format. Submissions still use semicolons. Legacy `benchmark/scorer.py`, old suite
semantics, and their recorded evidence remain unchanged. Metrics use an in-memory
memo and never write to shared input-root caches.

## Panels and conditions

[`competition-panels-v1.json`](../../suites/competition-panels-v1.json) is the
availability catalog. The versioned natural-product and multiplex selection files
contain explicit molecule IDs and selection rules. Enrollment rejects the
repository's final slice before reading labels or raw spectra. Additional
exclusion files are additive. Every molecule must be marked development; the
current existing-data adapter supports the `train:<row>` provenance mapping.

* **Natural products with exact lookup identities withheld:** provider-designated
  NP examples with COCONUT membership and a positive NP score, using their actual
  measured raw train rows. These criteria are provenance evidence, not independent
  structural reauthentication. Class3 removes exact metric identities and aliases
  from every lookup view while retaining legitimate analogues. Correct products
  independently reconstructed by the generator remain legal and score normally.
* **Naturally absent independent chemistry:** explicitly unavailable until an
  eligible measured dataset with auditable structural absence evidence is
  enrolled. Merely declaring a molecule absent, finding it outside a small pool,
  or using a pretrained model of unknown provenance does not establish this.
* **Multiplex:** measured spectra of synthetic multiplex products, linked to the
  historical proxy membership/family table. Stress and diagnostic use only;
  never a stand-in for natural-product generalization.

Class1 hides query observations and peak twins, including copies under different
keys and differences within 1e-4. Class2 additionally hides every exact-identity
reference, removes `in_library` evidence, retiers library-only PubChem candidates
to B, and removes structures whose only admissible lookup source was the library.
Independent public structural annotations/counts remain. Class3 additionally
removes exact target structures and aliases from the permitted pool. Alias maps
support the repository's molecule-ID keys and explicit molecule-key maps; the
builder also rescans actual SMILES identity so an arbitrary source key cannot
bypass hiding.

Judge metadata characterizes the nearest permitted structural analogue using
Morgan radius-2/2048-bit Tanimoto, with `close >= 0.5` and `distant < 0.5`.
This is scoped to the actual permitted pool and is a diagnostic definition, not
a validated biological-family split. The optional split contract adds frozen family tokens, source history and
confirmation exclusions. Only the opaque split identity enters serving; the judge
retains the membership and training-exposure audit.

## Run it

Use the compatible interpreter printed by `lab bootstrap`:

```sh
python lab competition enroll-dev \
  --input-root /path/to/shared/read-only-inputs \
  --selection suites/competition-natural-products-v1.json \
  --output build/lab/my-panel/enrollment.json

python lab competition build-panel \
  --enrollment build/lab/my-panel/enrollment.json \
  --raw-source /path/to/inputs/data/competition/train.parquet \
  --library /path/to/inputs/build/clean/combined.parquet \
  --pool /path/to/inputs/build/pool/pool.parquet \
  --alias-map benchmark/frozen/alias_keys_t1.json \
  --exclude-ids benchmark/frozen/final_slice_t1.txt \
  --output build/lab/my-panel/frozen

python lab competition predict \
  --serving build/lab/my-panel/frozen/serving \
  --method merge_rerank_combined3_regroup_top300_poolstruct_class3_c3 \
  --checkpoint /path/to/inputs/build/ranker/checkpoints/final/best.pt \
  --glacier /path/to/inputs/build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt \
  --output build/lab/my-panel/candidate

python lab competition judge \
  --judge build/lab/my-panel/frozen/judge \
  --candidate build/lab/my-panel/candidate \
  --baseline build/lab/my-panel/baseline \
  --output build/lab/my-panel/comparison
```

Run baseline with the same `predict` command and the base method (without
`_class3_c3`). `--candidate-tiers` controls simple retrieval methods; merge methods
must match their registered tier scope and contradictory requests fail.
`--side-pool` admits a pool into panel construction, never a bypass at prediction.

The committed [smoke recipe](../../experiments/competition-judge-panels.json)
demonstrates the full reusable graph:

```sh
python lab plan --experiment experiments/competition-judge-panels.json
python lab run --experiment experiments/competition-judge-panels.json
```

Its code-file inputs record this assignment's absolute worktree paths; regenerate
those paths for another checkout while keeping the frozen selection and model
bytes. Raw/scientific inputs resolve through the assignment's read-only input root.
The producers are `labtools.stages.competition:enroll`, `:panel`, `:predict`, and
`:judge`. The panel stage publishes separate serving and judge outputs; prediction
depends only on serving, so its stage request never includes labels. Directory
publication and repeat-run reuse are tested on synthetic raw fixtures.

The smoke explicitly limits the library to provider NP examples and the pool to
25-ppm query windows plus the retained library structures. Full pool construction
currently loads and canonicalizes the selected structural table in memory and
computes nearest-analogue fingerprints. **Unbounded 93-million-row full-view
operational validation is pending.** Do not interpret the bounded run as a
full-scale resource or scientific validation. Build counts/timing and all exact
ranked lists are retained in the evidence under
[`results/evaluation/competition-judge-panels`](../../results/evaluation/competition-judge-panels).
