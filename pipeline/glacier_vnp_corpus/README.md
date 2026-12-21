# GLACIER biosynthetic-derivative corpus (Track Y2)

This package builds a training corpus of synthetic Bruker timsTOF spectra for about 1,000,000 molecules that are
one biosynthetic step away from a COCONUT natural product. The spectra come from the GLACIER v2 simulators:
`s3_arm3_v2.pt` for `[M+H]+` and `s3_neg_v2.pt` for `[M-H]-`, at 20, 40 and 60 eV plus the Enveda-weighted stepped
merge. No molecule in the corpus is an evaluation answer, a banned or protected molecule, or a close analogue
(Morgan-2048 Tanimoto at or above 0.72) of an evaluation molecule.

The package touches no existing pipeline file: `pipeline/isomer_rank/stage.py` and `pipeline/config.py` are
unchanged.

## Steps

| Step | Command | Where it runs | Output under `build/w16b_y2_glacier_vnp_corpus/` |
|---|---|---|---|
| 1. Parents | `build.py parents` | CPU, 4 workers | `parents.parquet` |
| 2. Children | `build.py enumerate` | CPU, 4 workers, resumable | `enum/chunk_*.parquet` |
| 3. Selection and leak filter | `build.py select` | CPU | `structures_1m.parquet`, `edges.parquet`, `known_edges.parquet`, `build_manifest.json` |
| 4. Independent leak audit | `audit.py` | CPU, 4 workers | `pipeline/results/w16b_y2_glacier_vnp_corpus/leak_audit.json` |
| 5. GPU smoke and parity | `launch.py smoke` | 1 Colab GPU: simulation at most 5 min, session at most 15 min | `sim/smoke/`, `sim/smoke/parity.json` |
| 6. Full simulation | `launch.py full --shard-idx i` | 2 to 3 Colab GPUs | `sim/full/shard_*.tar` |
| 7. Merge | `merge.py merge --sim-dir .../sim/full` | CPU | `spectra/spectra_{pos,neg}_NN.parquet`, `spectra/MANIFEST.json` |

Run every CPU step as `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I <script>`.
Steps 5 and 6 need the coordinator's approval (`--confirm-gpu-spend`) and a reviewer's `PASS` record that names the
current commit (`--review-record FILE`). Without both, the launcher refuses to allocate. `launch.py plan` and
`--dry-run` spend nothing.

## Parents

The parents are the COCONUT rows of `build/pool/pool.parquet` (CC0) with mass 150 to 1,200 Da, a single neutral
component, the 10 competition elements and a valid RDKit SMILES. Stereochemistry is removed. The build drops a
parent when its pool key or its recomputed IK14 is in the exclusion set, and when its Morgan-2048 Tanimoto to an
evaluation molecule or a validation molecule is 0.72 or more. One parent is kept per IK14.

## Children

`derivatives.enumerate_parent` makes the 1-step children of one parent from two sources:

- the curated biosynthetic reactions (`CURATED_REACTIONS`: glycosylation, methylation, hydroxylation, acylation,
  prenylation, redox and others), applied to the parent formula plus the reaction's formula change;
- the COCONUT matched-molecular-pair transforms (`coconut_mmp_lib.json`, count at least 28): R-group swaps,
  R-group deletions and hydrogen-to-group additions on single acyclic cuts.

Every child keeps exact formula conservation (child formula = parent formula + the transform's change), stays
neutral and within 150 to 1,200 Da, adds no new unstable motif, and must be simulable by GLACIER in both polarities.
A parent yields at most 6 children. They are taken in a round-robin order over reaction families. Each parent has its
own seeded, weighted family order, so the corpus covers every family instead of the first few.

## Selection and leak exclusion

The selection removes children in this order:

1. children whose plain IK14 is in the exclusion set: the standard ban list (15,330 keys), the protected keys
   (`final_slice_t1`, 579) and the MA-0B identities;
2. children that are already known molecules (any COCONUT IK14, any parent IK14, or a reference-library key); they
   have measured or simulated spectra already, and their links are kept in `known_edges.parquet`;
3. duplicate children (one row per child IK14, with the best parent link and the number of parents);
4. children with Morgan-2048 Tanimoto at or above 0.72 to any evaluation molecule or any validation molecule;
5. children whose competition key (tautomer-canonical IK14) is banned. This key is computed for every selected
   child whose formula equals a banned molecule's formula.

The evaluation molecules are the dev folds 0 to 4 of the four development datasets and the `boardsim_ac dev_2_3`
queries: 11,225 rows. The build rebuilds this set and checks that it equals the peer pair pack's
`eval_fp2048.npy` (SHA-256 pinned in `common.py`) row for row. The validation molecules are the peer pair pack's
validation split. No CASMI file, no `sealed_1_3` row and no external-check record is read.

## Independent audit

`audit.py` trusts nothing the builder computed. From the SMILES columns alone it recomputes every IK14 and every
fingerprint with a different RDKit API, and the exact maximum Tanimoto with a different algorithm (a float32 matrix
product over all reference rows, no pruning). It checks key overlap with every ban set for children and parents, and
the competition keys of a 20,000-molecule random sample. It exits 1 when any count is not zero.

## Spectra

`simulate.py` featurizes each molecule once and runs both polarity models on it. It writes the 20, 40 and 60 eV
spectra (64 strongest peaks each) and the stepped merge (100 strongest peaks), m/z ascending, base peak 1.0, TF32
off. A batch that fails index validation or runs out of GPU memory is retried one molecule at a time; a molecule
that still fails gets empty spectra and `ok = false`. Each chunk is appended to a tar after it finishes, so a stopped
session still returns its finished chunks, and a relaunch skips them and asks only for the time of the rows left.

After its first chunk, each simulator process projects the CU of the rows it still has to do. It aborts only when
that projection is above `--max-total-cu`: the shard's share of the cap (33.33 CU of 100 with 3 shards). This catches
a CPU fallback or a far slower GPU. A shard that needs more than one session is not aborted. Its wall-clock guard
stops it cleanly before the session ends, and a relaunch continues it. Each session uploads its own code bundle
(`/content/job_code_<label>.tar.gz`), so the 3 shard launchers can run at the same time from the same `sim/full/`.

On CPU, per molecule, featurization takes about 7 ms and peak post-processing about 9 ms, while the model forward
for both polarities takes about 565 ms. On a GPU the forward becomes short, so one process would leave the GPU idle
during its CPU work. The launcher therefore runs 3 simulator processes per GPU (`--gpu-procs`), each on an
interleaved third of the shard, so that one process's CPU work overlaps another's forward pass.

`merge.py parity` recomputes the first 48 smoke molecules on CPU and compares them spectrum by spectrum. The
criterion was fixed before any GPU run from the GLACIER v2 record (mean cosine 0.99996, minimum 0.9969 over 200
molecules, TF32 off): `PASS` when the mean cosine is at least 0.9999, every spectrum is at least 0.99, and the same
molecules succeed on both devices.

## Schema

`structures_1m.parquet`, one row per child, sorted by `child_ik14`:

| Column | Type | Meaning |
|---|---|---|
| `row` | int64 | row number 0 to n-1; spectra join on it |
| `child_ik14`, `child_smiles` | large_string | child identity (GLACIER-canonical, stereo-free SMILES) |
| `child_formula`, `child_formula_key` | large_string, uint64 | Hill formula and its packed key |
| `exact_mass`, `n_heavy` | double, int16 | monoisotopic neutral mass, heavy atoms |
| `parent_ik14`, `parent_smiles` | large_string | the best parent link |
| `transform_id`, `family`, `source_type` | large_string | the transform, its family, and `curated_rxn` or `coconut_mmp` |
| `support` | float | the curated reaction's priority or the MMP transform's COCONUT count |
| `delta` | list of int64 | the formula change, per element in the order C, H, N, O, P, S, F, Cl, Br, I |
| `tanimoto_to_parent` | float | Morgan-2048 Tanimoto between child and parent |
| `accept_rank`, `n_parents` | int16, int32 | rank of the child among its parent's children; number of parents that make it |
| `competition_key` | large_string | tautomer-canonical IK14 when it was computed, else empty |
| `max_tanimoto_to_eval` | float | exact maximum Tanimoto to the evaluation and validation fingerprints together (always below 0.72) |
| `pos_simulable`, `neg_simulable` | bool | GLACIER can featurize it for `[M+H]+` and `[M-H]-` |

`spectra/spectra_{pos,neg}_NN.parquet`: `row` (int64), `child_ik14` (string), `polarity` (`pos` or `neg`), `ok`
(bool), then `mz_20`, `in_20`, `mz_40`, `in_40`, `mz_60`, `in_60`, `mz_stepped`, `in_stepped` (lists of float32;
m/z non-decreasing, base peak 1.0, at most 64 peaks per energy and 100 in the stepped merge). GLACIER emits two
peaks with exactly equal m/z for a few molecules: 48 spectra in the 1,050,000-molecule corpus. The simulator keeps
them as they are.
