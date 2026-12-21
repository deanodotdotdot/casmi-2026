# Track Y2: a leak-free set of 1,050,000 biosynthetic derivatives for GLACIER spectra

The corpus is finished. It has 1,050,000 unique molecules, each one biosynthetic step away from a COCONUT natural
product, and their GLACIER v2 spectra: `[M+H]+` and `[M-H]-` at 20, 40 and 60 eV plus the stepped merge, 2,100,000
molecule-polarity rows, all `ok`.
- **Leak audit:** it passes. Every one of its 18 zero-tolerance counts is 0. The closest molecule to any evaluation
  molecule has Morgan-2048 Tanimoto 0.7196 (the limit is below 0.72).
- **Spectra check:** it passes, an independent check of all 66 counts that must be zero, and a CPU recomputation of 48
  random molecules (mean cosine 0.999974).
- **Compute:** 3 L4s simulated the corpus at about 72 molecules per second each. Track Y2 used at most 12.97 CU in
  all, smoke run included.
- **Location:** everything is in `build/w16b_y2_glacier_vnp_corpus/`, listed with SHA-256 in its `MANIFEST.json`.

Verdict: `INFRA`. This is a training corpus, not a model change, so no judge run applies.

The code is in [`pipeline/glacier_vnp_corpus/`](../../glacier_vnp_corpus/README.md); its README describes each step
and the exact schema. `pipeline/isomer_rank/stage.py` and `pipeline/config.py` are unchanged (+0 lines each).

## Result

| Quantity | Value |
|---|---|
| Molecules in `structures_1m.parquet` | 1,050,000 (target 1,000,000) |
| Distinct parents of those molecules | 352,224 |
| Molecules from curated reactions / from COCONUT R-group transforms | 780,147 / 269,853 |
| Leak-free unique molecules available (the table takes the first 1,050,000) | 1,951,292 |
| Molecules left in the reserve after the last filter | 59,917 |
| Audit counts that must be zero | 18 of 18 are 0 |
| Highest Tanimoto of a molecule to an evaluation molecule / a validation molecule | 0.719626 / 0.719512 |
| Highest Tanimoto of a parent to an evaluation molecule / a validation molecule | 0.719626 / 0.719697 |
| SHA-256 of `structures_1m.parquet` | `b25792999bcab4eb109987e4a149bf9c0bd323115cc2fc415ae3dedffe7dfa89` |
| Spectra rows, `[M+H]+` / `[M-H]-` (all `ok`) | 1,050,000 / 1,050,000 |
| Spectra check: counts that must be zero; CPU recomputation of 48 molecules | 66 of 66 are 0; mean cosine 0.999974, minimum 0.99648 |
| L4 throughput, 3 processes per GPU | 71.8 to 72.5 molecules per second |
| Compute used (smoke and full build, upper bound from session time) | 12.97 CU (expected 14.1, worst case 19.8) |
| SHA-256 of `MANIFEST.json` (26 files, 3,802,453,111 bytes) | `38592c94ebd77ca03df44d83210509a138caf694972a41121ccedb28a3924ec4` |

## How the molecules were chosen

**Parents.** COCONUT has 471,562 rows in `build/pool/pool.parquet`. The build kept a row when its mass is 150 to
1,200 Da (451,318), its pool key is not excluded (7,745 removed), its SMILES gives one neutral component with only
the 10 competition elements (436,860), and its recomputed IK14 is not excluded (255 removed). One row per IK14 was
kept (436,585). Then 83,947 parents with Tanimoto 0.72 or higher to an evaluation or validation molecule were
removed. That left 352,638 parents.

**Children.** Each parent got at most 6 one-step children, from the curated reactions (`CURATED_REACTIONS`) and from
the COCONUT R-group transforms (`coconut_mmp_lib.json`). Each child conserves the formula exactly (parent formula
plus the transform's change), is neutral, has mass 150 to 1,200 Da, adds no unstable group, and can be simulated by
GLACIER in both polarities. A parent's children come in a round-robin order over reaction families; each parent has
its own seeded order. The step made 2,115,035 child rows from 352,599 parents in 67 minutes on 4 CPU workers.

**Selection.** The step removed these child rows in order:

| Filter | Removed | Left |
|---|---|---|
| Plain IK14 in the exclusion set (15,330 banned keys, 579 protected keys, 1,311 MA-0B keys) | 4,044 rows | |
| Already a known molecule (a COCONUT IK14, a parent IK14 or a reference-library key) | 111,247 rows | 1,999,744 rows |
| Duplicate child IK14 (the best parent link is kept, the parent count is recorded) | | 1,962,176 molecules |
| Tanimoto 0.72 or higher to an evaluation or validation molecule | 10,884 | 1,951,292 |
| Competition key (tautomer-aware IK14) banned, checked for the 406,762 candidates whose formula is a banned molecule's formula | 83 | |

The first 1,050,000 leak-free molecules in a fixed order were kept: lowest rank among their parent's children
first, then a stable hash of the IK14. So almost every parent contributes 2 or 3 children before any parent
contributes a fourth (ranks 0, 1, 2, 3: 330,136, 328,030, 325,852 and 65,982 molecules).

The largest families are hydroxylation (150,278), methylation (130,413), R-group swap (104,002), hydrogen-to-group
addition (101,190), redox (94,987) and glycosylation (80,709). The full count per family is in
[`build_manifest.json`](build_manifest.json). Molecule masses: median 426.2 Da, 10th to 90th percentile 264.1 to
750.2 Da. Tanimoto from child to parent: median 0.73, 5th to 95th percentile 0.51 to 0.89.

## Leak audit

`pipeline/glacier_vnp_corpus/audit.py` uses only the SMILES columns of the table. It recomputes every IK14 and every
fingerprint itself, with a different RDKit fingerprint API than the builder (`AllChem.GetMorganFingerprintAsBitVect`).
It computes the exact maximum Tanimoto with a different algorithm: a float32 matrix product over every reference
row, with no pruning. It rebuilds the ban lists itself. Record: [`leak_audit.json`](leak_audit.json) (1,512 s on 4
workers).

| Count that must be zero | Value |
|---|---|
| Child IK14 differs from the IK14 recomputed from its SMILES / the same for parents | 0 / 0 |
| Duplicate child IK14 / child equal to its parent | 0 / 0 |
| Child that is unparsable, charged, multi-component, outside 150 to 1,200 Da, has another element, or cannot be simulated in a polarity | 0 |
| Parent with any of those problems (simulability not required) | 0 |
| Child IK14 in the banned keys / protected keys (`final_slice_t1`) / MA-0B keys | 0 / 0 / 0 |
| Parent IK14 in the banned keys / protected keys / MA-0B keys | 0 / 0 / 0 |
| Stored competition key (384,743 keys) in any ban set | 0 |
| Competition key of a random sample of 20,000 children (seed 20261208) in any ban set | 0 |
| Child with Tanimoto 0.72 or higher to an evaluation molecule / a validation molecule | 0 / 0 |
| Parent with Tanimoto 0.72 or higher to an evaluation molecule / a validation molecule | 0 / 0 |

The evaluation molecules are the dev-fold-0-to-4 answers of the four development datasets plus the
`boardsim_ac dev_2_3` queries: 11,225 rows. The audit compares the children with the peer file
`/home/dean/mass-spec-4-045659-w16-big1-neural-editor/build/w16_big1_neural_editor/pair_pack/eval_fp2048.npy`
(read only, SHA-256 `532e7630db1a76e787b483bd2191559a70ffcdc9090c00163bce575d85c58877`, 11,225 rows). The audit's
own rebuild of those 11,225 fingerprints equals the peer file row for row (as a multiset). The validation molecules
are the 32,772 molecules (31,384 distinct fingerprints) of the same pair pack's validation split.

Quantiles of the maximum Tanimoto from a child to the evaluation molecules: median 0.339, 90th percentile 0.500,
99th 0.644, 99.9th 0.704, maximum 0.7196.

No CASMI file, no `sealed_1_3` row and no external-check record was read.

## The first build failed the audit

The first full build ([`leak_audit_first_build_FAIL.json`](leak_audit_first_build_FAIL.json)) had clean children,
but 5 parent molecules named in the table were close analogues of reference molecules: 3 of evaluation molecules (one
at Tanimoto 1.0) and 2 of validation molecules. The cause was deuterated COCONUT entries, such as
fluoranthene-d10. The parent preparation set each isotope to 0, but the former deuterium atoms stayed in the
molecule graph as explicit hydrogen atoms. The parent filter therefore fingerprinted a different graph from the one
the enumerator used: 22 parents had `[H]` in their stored SMILES, and one more had a different aromatic form.

The fix (commit `4619dfd9`) removes explicit hydrogens from each parent, and it stores each parent SMILES in the
form that the enumerator's own preparation gives back unchanged. The selection step now stops with an error if a
parent SMILES in the table differs from `parents.parquet`, or if a selected parent has Tanimoto 0.72 or higher. A
test covers deuterated and stereo-hydrogen parents. The rebuild removed exactly those 5 parents (352,643 became
352,638) and their 30 child rows (2,115,065 became 2,115,035).

## Pre-GPU review

The first review (`rev-y2-glacier-pregpu`, board post #36, at `c05d652f`) passed the leakage audit, the simulation
settings and the diff scope. It checked:
- 2,000 random rows itself with RDKit and brute-force Tanimoto: 0 problems;
- the 3,723 molecules that share a formula with an unresolved banned key: 0 ban hits;
- 12 molecules simulated on CPU, identical to the production GLACIER store code.

It BLOCKED the GPU launch on two launcher bugs, both now fixed and tested:

1. **Code bundle:** the 3 parallel shard launchers built the same local code bundle in `sim/full/` at the same
   time. Each session now has its own bundle, `/content/job_code_<label>.tar.gz`.
2. **First-chunk abort check:** the simulator projected the time of the whole shard, not of the rows still to do. It
   also aborted when a shard needed more than one session, instead of saving its finished chunks. Now:
   - it projects only the remaining rows;
   - it aborts only when the projected CU is above the shard's 33.33 CU share;
   - a relaunch sizes its timeout for the rows left.

The review also suggested 3 smaller changes, all made:
- parity ignores the older copy of a molecule when the smoke run is repeated;
- the smoke processes stop at 4.5 min instead of 2 min;
- `summary.json` names the new commit.

## Schema

`structures_1m.parquet` has one row per molecule, sorted by `child_ik14`, with these columns: `row`, `child_ik14`,
`child_smiles`, `child_formula`, `child_formula_key`, `exact_mass`, `n_heavy`, `parent_ik14`, `parent_smiles`,
`transform_id`, `family`, `source_type`, `support`, `delta`, `tanimoto_to_parent`, `accept_rank`, `n_parents`,
`competition_key`, `max_tanimoto_to_eval`, `pos_simulable`, `neg_simulable`. The types and meanings are in the
[package README](../../glacier_vnp_corpus/README.md#schema). `edges.parquet` lists all 1,079,966 parent-to-child links
of the selected molecules, and `known_edges.parquet` lists the 111,247 links to molecules that are already known.

The spectra are in `spectra/spectra_{pos,neg}_NN.parquet`: 11 files per polarity, about 100,000 molecules per
file, joined to the structures on `row`. `spectra/MANIFEST.json` gives the rows, bytes and SHA-256 of every file.
The columns are `row`, `child_ik14`, `polarity`, `ok`, and m/z and intensity lists (float32) at 20, 40 and 60 eV plus
the stepped merge.

## GPU smoke run (done, 8 December 2026)

The coordinator approved the smoke run on one L4 (board post #40) after the reviewer's `PASS` on `dae8cf00` (post
#38). The command was:

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py smoke --gpus L4 \
    --confirm-gpu-spend --review-record build/w16b_y2_glacier_vnp_corpus/review_pregpu_dae8cf00.md
```

The first two L4 requests failed with "503 Service Unavailable" after about 3 minutes each, with no VM allocated. The
third request got an L4 and ran: [`smoke/`](smoke/) holds the plan, the process manifests, the parity record, the
ledger and the logs.

| Result | Value |
|---|---|
| Molecules simulated, both polarities | 1,000 of 1,000, all `ok`; 0 NaN intensities, 0 empty spectra |
| Peaks per spectrum | 64 at each of 20, 40 and 60 eV, 100 in the stepped merge; base peak 1.0, m/z ascending |
| GPU | NVIDIA L4, 3 simulator processes, TF32 off |
| Throughput at steady state (without each process's first chunk) | **62.6 molecules per second** |
| Throughput over all chunks (the first chunk includes the CUDA warm-up of about 6 s) | 44.4 molecules per second |
| CPU parity, 48 molecules × 2 polarities × 4 spectra = 384 spectra | **PASS**: mean cosine 0.999992, minimum 0.99945, 100% same peak count, 0 success mismatches |
| Session time, from the allocation request to `colab stop` | 299.5 s |
| Tar bytes per 1,000 molecules | 5,345,280 |

**Compute used.** The L4 session lasted at most 299.5 s, which is at most 0.23 CU at 2.73 CU per hour. The account
balance fell 0.77 CU over all three tries (05:22 to 05:36, 1013.47 to 1012.70 CU). Most of that came from the Y3
track's L4, which ran during the whole time: 853 s at 2.73 CU per hour is about 0.65 CU. The balance alone cannot
separate the two sessions, so our cost is between 0.12 and 0.23 CU. `colab sessions` showed no session of ours after
the run.

**What the smoke changed.** A shard's results are much larger than I assumed: 5.4 KB per molecule, so about 1.9 GB
for 350,000 molecules, not 0.4 GB. The chunked downloads in this repository's other Colab logs ran at 2.3 to 19 MB/s.
The launcher now sizes the time it allows for the download from the shard size, at 2 MB/s plus 2 minutes: 1,065 s
for a full shard. This adds about 0.5 CU to each shard's worst case. The smoke's own times do not change.

## Full build (done, 8 December 2026)

The coordinator approved the full build on 3 L4s (board post #45) after the reviewer's delta `PASS` on `3827a99f`
(post #44). Every session ran commit `3827a99f`:

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/glacier_vnp_corpus/launch.py full --shard-idx {0,1,2} \
    --num-shards 3 --mols-per-sec 62.6 --gpus L4 --confirm-gpu-spend \
    --review-record build/w16b_y2_glacier_vnp_corpus/review_delta_3827a99f.md
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/glacier_vnp_corpus/merge.py merge \
    --sim-dir build/w16b_y2_glacier_vnp_corpus/sim/full
```

**GPU allocation.** Colab gave this account at most 2 L4s at a time. The Y3 track held one, so at first only shard 0
got an L4 (05:50). Shards 1 and 2 each made 4 requests, 2 minutes apart, and all were refused ("Allocation refused
(precondition failed)"). The coordinator then approved polling every 10 minutes, L4 only (option A, post #48).
Shard 1 got an L4 at 06:38 and shard 2 at 07:45. In total 16 requests got no VM (refused or `503`). They cost 0 CU.
The ledger is [`full/colab_cu_ledger.jsonl`](full/colab_cu_ledger.jsonl).

| Shard | L4 session (s) | CU at 2.73 CU/h | Molecules | `ok` | Throughput (3 processes) | Simulation (s) |
|---|---|---|---|---|---|---|
| 0 | 5,982.4 | 4.537 | 350,000 | 350,000 | 72.5 molecules/s | 4,865 |
| 1 | 5,529.2 | 4.193 | 350,000 | 350,000 | 71.9 molecules/s | 4,900 |
| 2 | 5,289.3 | 4.011 | 350,000 | 350,000 | 71.8 molecules/s | 4,915 |
| Total | 16,800.9 | **12.74** | **1,050,000** | **1,050,000** | | |

- **Compute used.** Each session time runs from the launcher's first balance reading to its last, so it includes the
  allocation wait: the CU are upper bounds. With the smoke run (at most 0.23 CU), Track Y2 used at most **12.97 CU**,
  against 14.1 CU expected and 19.8 CU worst case.
- **Balance deltas in the ledger.** The ledger's `spent_cu` (25.77, 22.56 and 19.27 CU) is the fall in the shared
  account's balance during each session. Other agents' GPUs ran at the same time, so it does not measure our cost.
- **Throughput.** It is 16% above the smoke's 62.6 molecules per second. The likely reason is that 2,000-molecule
  chunks spread the fixed work of each chunk better than the smoke's 100-molecule chunks. I did not test this.
- **Runs.** No simulator process aborted, and none needed a second session. All 9 process manifests say `complete`
  with TF32 off ([`full/`](full/)).
- **Download.** 9 tars, 5,021,071,360 bytes, each checked by SHA-256 on arrival, in 3.1 to 4.5 minutes per shard.
- **Setup errors.** Some setup and status commands timed out once and succeeded on the client's retry. No run lost
  data.

**Merge.** `merge.py merge` read 531 chunks (9 processes × 59) in 44 s with a peak memory of 0.93 GB. It wrote 11
files per polarity to `build/w16b_y2_glacier_vnp_corpus/spectra/`, 3,681,133,991 bytes in total, and
`spectra/MANIFEST.json` ([copy](full/spectra_MANIFEST.json)). It found 0 duplicate rows and 0 key mismatches.

**Independent check of the spectra** ([`verify_spectra.py`](verify_spectra.py) →
[`spectra_verify.json`](spectra_verify.json), 49 s, peak memory 2.7 GB): `PASS`.

- **Zero counts.** All 66 counts that must be zero are 0:
  - every file's rows, bytes and SHA-256 match the manifest;
  - each structure row 0 to 1,049,999 appears exactly once per polarity, with the right `child_ik14`;
  - no empty spectrum, no NaN or negative intensity, and no m/z that goes down inside a spectrum;
  - no spectrum above 64 peaks per energy or 100 stepped;
  - every base peak is 1.0.
- **Molecules.** 1,050,000 of 1,050,000 are `ok` in both polarities.
- **CPU recomputation.** 48 random molecules (seed 20261208) cover all 9 simulator processes, for 384 spectra:
  mean cosine 0.999974, 1st percentile 0.99959, minimum 0.99648 (row 213328, `[M+H]+`, 60 eV), 100% same peak count
  and 0 success mismatches. `PASS` under the smoke's criterion. The minimum is within the GLACIER v2 record's
  (0.9969 over 200 molecules). A row mix-up between shards or processes would fail this check.

**Equal m/z in a few spectra.** In 48 spectra, two adjacent peaks have exactly the same m/z. They come from 27 of the
2,100,000 molecule-polarity rows. The same code on this CPU gives the same ties for these molecules, so GLACIER itself
emits them; the GPU and the merge do not cause them. I left the spectra as GLACIER wrote them. So m/z is
non-decreasing, not strictly ascending, in these 48 spectra. A consumer that bins m/z is not affected; one that needs
distinct m/z values should merge the pair. The smoke's "m/z ascending" check covered only the first 1,000 molecules,
which have no ties.

**Corpus manifest.** [`write_corpus_manifest.py`](write_corpus_manifest.py) wrote
`build/w16b_y2_glacier_vnp_corpus/MANIFEST.json` ([copy](corpus_MANIFEST.json); 5,704 bytes, SHA-256
`38592c94ebd77ca03df44d83210509a138caf694972a41121ccedb28a3924ec4`). It lists rows, bytes and SHA-256 of the 26
deliverable files: the structure table, the two link tables, the 22 spectra files and the spectra manifest. It also
gives the verdicts of the leak audit and the spectra check.

### The plan before the run

At the smoke's 62.6 molecules per second, each shard was planned at 93.2 minutes of simulation, an 8,700 s session
timeout (simulation × 1.25 + 600 s setup + 1,065 s download) and 4.69 CU expected (6.60 worst case), with a simulator
abort limit of 33.33 CU ([`cu_plan_measured_62.6.json`](cu_plan_measured_62.6.json),
[`full_shard0_l4_dry_run.launch.json`](full_shard0_l4_dry_run.launch.json)). On A100 the same throughput would have
cost 61.9 CU, and on H100 92.9 CU. The CPU work in each process limits the throughput, so L4 was the choice. Before the
smoke, the estimate came from the GLACIER negative-mode record ([`glacier_neg`](../glacier_neg/README.md)): about 77
molecules per second ([`cu_plan.json`](cu_plan.json)).

## Files

| File | Rows | Bytes | SHA-256 |
|---|---|---|---|
| `build/w16b_y2_glacier_vnp_corpus/structures_1m.parquet` | 1,050,000 | 94,368,077 | `b25792999bcab4eb109987e4a149bf9c0bd323115cc2fc415ae3dedffe7dfa89` |
| `build/w16b_y2_glacier_vnp_corpus/edges.parquet` | 1,079,966 | 23,015,663 | `56ffff49ff94a47e0c6fdfdc047dd5262063e2b62f892f12f507b6ed33712e74` |
| `build/w16b_y2_glacier_vnp_corpus/known_edges.parquet` | 111,247 | 3,930,655 | `c1b1d4e694c3f14affb5b612932fa73bc38fddd0a86b19942b3bd699455d4e93` |
| `build/w16b_y2_glacier_vnp_corpus/parents.parquet` | 352,638 | 38,769,454 | `b3e685680fa9412be9acec0206bdb9f438fa240c62fa3fe7d7dc119576c34f8e` |
| `build/w16b_y2_glacier_vnp_corpus/exclusion_fp2048.npy` | 42,443 | 10,865,536 | `1ee8d9b9ff74fd8070b30658409592266c2eac28ba69768539a18ff8a090f7ae` |
| `build/w16b_y2_glacier_vnp_corpus/spectra/spectra_{pos,neg}_00..10.parquet` | 2 × 1,050,000 | 3,681,133,991 | per file in `corpus_MANIFEST.json` |
| `build/w16b_y2_glacier_vnp_corpus/spectra/MANIFEST.json` | | | `7a477232c04edd001aa8778b544acd8d1d26254455a4dfcab1098190b91f80b1` |
| `build/w16b_y2_glacier_vnp_corpus/MANIFEST.json` | 26 files | 5,704 | `38592c94ebd77ca03df44d83210509a138caf694972a41121ccedb28a3924ec4` |

These files are outside git, in this worktree's `build/`. Records in this directory: `build_manifest.json` (the
build's counts and file hashes), `leak_audit.json` (`PASS`), `leak_audit_first_build_FAIL.json`, `cu_plan.json`,
`cu_plan_measured_62.6.json`, the two dry-run plans, `smoke/` (the smoke run's plan, process manifests, parity
record, ledger and logs, with the Colab notebook IDs redacted), `full/` (the 3 shard plans with results, the 9 process
manifests, the ledger, the merge output and the spectra manifest), `spectra_verify.json` with its script
`verify_spectra.py`, and `corpus_MANIFEST.json` with its script `write_corpus_manifest.py`. The 9 tars (5.0 GB) and
their extracted chunks (4.4 GB) stay in `sim/full/`. The merge can be run again from them.

## Reproduce

Each step runs as `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I`
with at most 4 worker processes:

```
pipeline/glacier_vnp_corpus/build.py parents                                   # 138 s
pipeline/glacier_vnp_corpus/build.py enumerate                                 # 67 min, resumable
pipeline/glacier_vnp_corpus/build.py select --n-target 1050000 --reserve 60000 # 19 min
pipeline/glacier_vnp_corpus/audit.py                                           # 25 min, exit 1 unless PASS
pipeline/glacier_vnp_corpus/launch.py full --shard-idx {0,1,2} ...             # GPU, about 92 min per L4 (above)
pipeline/glacier_vnp_corpus/merge.py merge --sim-dir .../sim/full              # 44 s, 0.93 GB
pipeline/results/w16b_y2_glacier_vnp_corpus/verify_spectra.py                  # 49 s, 2.7 GB, exit 1 unless PASS
pipeline/results/w16b_y2_glacier_vnp_corpus/write_corpus_manifest.py
```

Every order in the build is seeded or comes from a stable hash, so the same inputs should give the same table. A test
checks that one parent gives the same children twice. I did not rebuild the whole table twice to compare. The largest
memory use I saw was about 3.7 GB, in the audit's 4 workers plus its main process. I did not measure the peak of
the selection step.

## Tests

`pipeline/tests/test_w16b_y2_glacier_vnp_corpus.py`: 30 fast tests and 3 slow tests pass. The slow tests use the
real checkpoints, the pinned peer evaluation file and the ban lists. The fast tests cover:

- the exact Tanimoto kernel against brute force;
- the audit's matrix product against the builder's kernel;
- deuterated parents;
- formula conservation;
- the simulator's sharding, resume and out-of-memory retry;
- the merge and the parity check;
- the review gate, the watchdog, the CU budget and the dry runs.

`scripts/run_tests.sh fast` after merging `main` (`f089e9cb`) into the branch: 1,706 passed, 16 skipped, 1 failed. The
failure is `test_w9g_metasci_wire.py::test_real_reference_metasci_overlay_under_5s`, a timing test outside this
package. It failed at a host load average of about 45, and it passed on a later single run. Before the merge, 2 more
Colab tests failed because they expected the old 800 CU floor; `main`'s commit `93718825` fixed them.

## For the integrator

- **CURRENT.md:** no change. No model uses the corpus yet. A training track that uses it should cite
  `MANIFEST.json`'s SHA-256.
- **HISTORY.md:** one line, proposed: "8 Dec 2026, Track Y2: leak-free GLACIER v2 corpus of 1,050,000 biosynthetic
  derivatives (both polarities, 20/40/60 eV + stepped), audit and spectra check PASS, 12.97 CU on L4."
- **Install:** when this merges, install the files in the table above in the main checkout's
  `build/w16b_y2_glacier_vnp_corpus/`, read-only, with the sizes and SHA-256 in `corpus_MANIFEST.json`
  (`spectra/` and `MANIFEST.json` included). The tars in `sim/full/` are not needed.
- **Equal m/z:** a consumer that needs distinct m/z values should merge the 48 pairs described under "Full build".
