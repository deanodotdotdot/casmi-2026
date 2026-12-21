# Track B v2: pre-GPU engineering

This branch prepares `F1-AcqMixture-CE v2` for one independent pre-GPU review.
All work is local CPU work. No accelerator was allocated and no compute units were spent.
The default model has not been trained. This is an infrastructure record, not evidence
that the proposed signal improves candidate discrimination.

## Model and score

The default model has **8,183,341 parameters**: a two-layer GINE local stem and four
shortest-path Graphormer layers (`d=256`, eight heads, feed-forward width 1,024).
Mean and maximum atom pools describe each molecule and each fragment. A shared
three-layer nonlinear readout predicts five relative-energy fragment distributions.
The acquisition head predicts simplex weights on the physically supported energy grid.
Training retains physical ladder reconstruction, signed trajectory supervision,
unknown-energy reconstruction, and measured same-formula contrast.

The model has no instrument embedding. It conditions on adduct, polarity, CE kind,
an explicit unknown indicator, and five relative-energy embeddings. These embeddings
start at standard deviation 0.05. The real batch construction retains physical scan
metadata, masks conditioning tokens at 10%, and exercises missing and unknown CE tokens.
Unit tests accumulate physical-loss gradients for every row of all five conditioning
embeddings through `PhysicalBatchDataset` and `DataLoader`.

The graph builder removes stereochemistry and atom maps, then reparses canonical
SMILES. It retains isotope labels. It enumerates one-bond cleavages, two-bond ring
fissions, and two-bridge chain cleavages. Secondary variants include water, CO, CO2,
methanol and ammonia loss, with -2, -1, +1 and +2 hydrogen transfers. Element counts
must permit each neutral loss. Variants retain the core atom pool and carry loss and
hydrogen-shift descriptors. Deduplication uses `(rounded exact mass in mDa, core atom
bitmask)`. At most 192 fragments survive. Half the budget is available to intact cores.
Core classes fill this budget in strict order: one-bond cuts, ring two-bond cuts,
then chain two-bond cuts. Only the class that exceeds the remaining core budget
is subsampled. Quadratic chain cuts cannot displace one-bond or ring fragments.
Variant rounds visit cores in descending mass order, one variant per core per round:
+1 H, -1 H, each neutral loss, +2 H, then -2 H. Cores and resulting variant masses
must both be at least 50 Da. Small intact cut fragments remain available. Ring-pair
enumeration is bounded at 2,048 pairs; two-bridge subsets stop at 1,024 distinct cores.
This is a finite two-cut method, without recursive fragmentation trees.

For each nonempty query scan, the primary score is exactly the prescribed operation:

```
S_corr(c | q) = sim(pred(c, acquisition_q), q)
               - mean_b sim(pred(c, acquisition_q), background_b)
```

The same prediction and acquisition are used in both terms. The scorer averages
scan scores and writes both `S_corr` and diagnostic `S_raw`. It does not append a
candidate-only trajectory score or refine predictions against the measured query.
Empty scans contribute exact zero; an entirely empty query returns zero before
candidate featurization or background lookup.

If `sim(c,s) = a(c) + r(c,s)`, subtraction removes `a(c)` algebraically. The unit test
also checks the actual similarity implementation: averaging corrected scores over
the fixed bank eliminates the mean difference between a one-fragment and a three-
fragment prediction. This tests cancellation of the bank mean, not a guarantee of
zero bias for every possible query population. The Twin-Swap difference cancels any
candidate-only additive term. With compatible acquisition/bucket conditions it also
cancels the fixed candidate background term. Background terms that depend on differing
query acquisitions can affect Twin-Swap; the implementation keeps that dependence.

## Pack and leakage checks

The physical cohort is reused from the verified v1 pack in the sibling worktree:
`/home/dean/mass-spec-2-544246-s1-acqmix/build/orth_acqmix/pack/`.
Only graph features and the background bank are rebuilt. Each reused table and the
peak tensor is checked against the source manifest SHA-256 before use.

| Item | Count |
| --- | ---: |
| Molecules | 93,307 |
| Training / validation molecules | 84,060 / 9,247 |
| Physical scans | 703,029 |
| Physical tasks | 210,735 |
| Ban union: canonical / alias keys | 15,330 / 623 |
| Total banned keys | 15,953 |
| Banned identity overlap | 0 |
| Train/validation molecule overlap | 0 |
| Train/validation scaffold overlap | 0 |
| Maximum fragments | 192 |
| Background reference buckets | 55 (36 known-polarity, 19 pooled unknown) |
| Real spectrum slots per bucket | 128 |
| Unique background spectra | 3,779 |
| Background validation / banned identities | 0 / 0 |
| Locked paths opened during build | 0 |

The bank uses only nonempty training spectra and groups by polarity and 100-Da
measured precursor-mass bin. Thirteen sparse reference buckets contain fewer than 128 unique
spectra; their deterministic hash order is cycled to 128 slots. No synthetic spectra
are created. A missing mass bin uses the nearest populated bin of the same polarity,
with ties resolved by sorted bin order. For unknown query polarity, a fixed pooled-training reference marginalizes over the observed training polarities. Source polarity is retained separately from the reference label.
Background scan indices, observation keys and molecular identities are stored in
`bg_bank.npz`. The full bank is copied beside checkpoints; its scoring tensors and
SHA-256 are embedded in every checkpoint. The scorer verifies the external bank
against the embedded tensors.

Archive: `build/orth_acqmix_v2/pack_acqmix_v2.tar.gz`, **401,036,110 bytes** (382.46 MiB).
SHA-256: `a2b9b470dd5c86096f00023deb8d4e0ce351234b549232ff177ea505522ae448`.
Background SHA-256: `ebf2de15af6e7969d8595de2c1ec7f05cdb8e95ec538f1d340bfa4ef16044c0a`.
The committed `pack_manifest.json` records every file's size/hash and the opened-path audit.
Peak parent RSS during construction was 3,076,866,048 bytes; four single-thread workers
were used. Outputs remain under this worktree's `build/orth_acqmix_v2/`.

## Fragment-budget correction after review

The rebuilt pack has an independent audit of 1,000 evenly spaced molecules. It
compares saved NPZ atom memberships with RDKit `FragmentOnBonds` one-bond cuts.
It retains **19,403 / 19,404 one-bond cores (99.994846%)**. One molecule has 96
one-bond cores and only 95 non-precursor core slots, so that class itself loses one
core. No ring or chain fragment displaces a one-bond core. Ring two-bond cores fill
remaining slots before any chain two-bond core.

Of 191,712 audited fragment slots, **25,168 (13.128025%)** are below 50 Da. All are
intact cores; **zero variant slots are below 50 Da**. Unit regressions on two
31-heavy-atom flavonoid/terpene structures retain 100% of one-bond cores and give
every retained core of at least 50 Da a +1 H variant before second variants.
The manifest contains the aggregate counts; the per-molecule measurements are in
`build/orth_acqmix_v2/fragment_selection_audit.json`.

An independent serialized-bank check matched all 7,040 bank slots to real training
scan identities and exact saved peak tensors. It found zero banned or validation
background spectra and zero train/validation molecule or scaffold overlap. Its
record is `build/orth_acqmix_v2/pack_membership_check.json`.

The two-worker, task-batch-16 loader passed with a 1,024 open-file soft limit,
retaining NumPy candidate arrays and at most **59 parent file descriptors**. The
record and reproduction script are `build/orth_acqmix_v2/fd_smoke.json` and
`build/orth_acqmix_v2/fd_smoke.py`. The 256-shard cache can hold all 183 graph shards.

## CPU verification

A real-pack 150-step smoke used `d=64`, two layers (one local and one global),
feed-forward width 128, task batch four, learning rate 0.002, seed 42, and zero loader
workers. `model_health.py` returned **PASS** for all 27 adapting modules. Minimum
relative L2 movement was **0.0218295456** in `transformer.0.norm1`.

| Scalar | Trained value | Actual bounds |
| --- | ---: | --- |
| Temperature | 1.9591877 | [0.5, 3.5] |
| Entropy weight | 1.0576947 | [0.2, 1.8] |
| Cosine weight | 0.9412641 | [0.2, 1.8] |

Every conditioning embedding row has a nonzero trained norm (minimum 0.3316474).
The health movements, scalars and embedding norms were also recomputed directly
from the saved checkpoint and its initialization tensors and match the JSON record
exactly; see `build/orth_acqmix_v2/tensor_health_check.json`. The checkpoint and
its full health record are in `build/orth_acqmix_v2/cpu_smoke/`. This compact smoke
checks training mechanics; it does not establish health of a future full-size run.

The unit suite also confirms all one-bond fragments survive on two 31-heavy-atom
flavonoid/terpene structures, every observable core receives a +1 H variant before
second variants, and no sub-50-Da core spends a variant slot. It confirms exact
checkpointed/non-checkpointed loss and gradient parity and completed-step checkpointing
after a training SIGTERM. It covers flavonoid and terpene ring cuts, chain cuts, neutral losses,
H transfers, exact stereo and atom-order invariance, all conditioning rows, both
batch-level sampling caps, CPU-safe RNG resume, prefetch-independent two-worker
resume batches, fixed-bank centering, exact empty-query zero, Twin-Swap cancellation,
locked-path rejection, default model forward/backward, and isolated cleanup configuration.
The final focused run passed 43 tests, including `test_agent_rules.py`. An additional audit used 17 real non-enveda-180 training tasks through the DataLoader; all 23 conditioning rows had nonzero loss gradients in its first batch. The smallest row gradient L1 sum was 2.03191e-07. Its full report and task indices are in `build/orth_acqmix_v2/gradient_audit/conditioning_gradients.json`.

The final selection smoke scored **30 molecules, 2,565 candidates and 67 scans**.
All `S_corr`, `S_raw`, blind and stereo scores were finite. Blind `max_abs=0.0`,
stereo `max_abs=0.0`, blind tie AUC `0.5000`, locked paths opened `0`, and background
mass-bin fallbacks `0`. Scores and controls are saved in
`build/orth_acqmix_v2/s_sel_smoke/`; `report.json` contains the exact opened-path audit.
Checkpoint SHA-256:
`d44429a2416f777f63cab625789311a0a0ace4b3a2a3ac8838c7b785658f12af`.

Final verification: **43 focused tests passed**; the four-worker fast suite passed
**1,538 tests with 16 skips** in 141.93 seconds. Summary validation and branch preflight
passed. Launcher dry-run, supervisor shell syntax, isolated bundle imports and bundled
source-hash parity passed. CUDA execution and a full signal scorecard were not run.
No protected external-check payload was read.

TIMS Bench scoring uses the frozen cube's `up_to_3_spectra__conditional_adducts.parquet` view. Its precomputed `answer_mass_inference` metadata is valid for this conditional same-formula comparison. It is not used for training, formula selection, adduct inference, or precursor-window choice. All other datasets use `up_to_3_spectra.parquet`. The opened-path audit records the actual view. `--plain-timsbench` selects the unlabelled TIMS Bench view and the fixed unknown-polarity reference instead. Full-scorecard donor and twin matching use the actual query-view metadata.

## Launcher

The dry-run builds a local reviewable code bundle and supervisor, without calling
a remote service. It retries H100, A100, then L4. Allocation has an outer time bound,
training has a shorter bound, and the worker translates SIGTERM to KeyboardInterrupt
so session cleanup unwinds. The shell EXIT trap uses `build_stop_cmd` with the exact
isolated `session_config_path(session, output / "colab_meta")` used for allocation.
Uploads go through `ColabSession.upload_file_chunked` with SHA verification; extraction
also asserts the archive SHA. Remote RDKit is pinned to 2026.3.3.

The plan uses task batch 16 and four persistent spawned DataLoader workers.
The shard cache holds up to 256 shards, enough for all 183 shards in this pack.
A module-level identity collator preserves candidate-graph NumPy arrays instead of
converting hundreds of arrays per batch to tensor shared-memory file descriptors. Sampling
is a deterministic function of the global step, so worker prefetch cannot alter
resume batches. Both the task sampler and expanded physical scans cap enveda-180
at 25%; loss weights are checked too. CPU and CUDA RNG state restore uses CPU uint8.
The launcher uses unbuffered Python logs, checkpointing every 500 steps, and artifact
sync every 1,800 seconds, including the background bank. Training monitors projected
compute use and exits cleanly above 1.25 times the reviewed budget.

CUDA execution and full-size GPU throughput remain unverified. Only the coordinator
may launch the prepared plan after independent pre-GPU PASS.

## Reproduction

Run from this worktree with its interpreter. The following commands allocate no GPU:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 .venv/bin/python -I pipeline/orth_acqmix_v2/pack.py --workers 4
nice -n 10 .venv/bin/python -I pipeline/orth_acqmix_v2/train.py --pack build/orth_acqmix_v2/pack --output build/orth_acqmix_v2/cpu_smoke --device cpu --hidden 64 --layers 2 --ffn 128 --max-steps 150 --batch-size 4 --num-workers 0 --lr 0.002 --ckpt-every 150 --max-cu-budget 1
.venv/bin/python -I pipeline/model_health.py build/orth_acqmix_v2/cpu_smoke/latest.pt.record.json
nice -n 10 .venv/bin/python -I pipeline/orth_acqmix_v2/train.py --pack build/orth_acqmix_v2/pack --output build/orth_acqmix_v2/gradient_audit --gradient-audit --max-cu-budget 1
nice -n 10 .venv/bin/python -I pipeline/orth_acqmix_v2/score_s_sel.py --checkpoint build/orth_acqmix_v2/cpu_smoke/latest.pt --output build/orth_acqmix_v2/s_sel_smoke --max-molecules 30 --batch-size 16
nice -n 10 .venv/bin/python -I pipeline/orth_acqmix_v2/colab_launch.py -s orth-acqmix-v2-review --max-cu-budget 20 --dry-run
nice -n 10 .venv/bin/python -I -m pytest pipeline/tests/test_orth_acqmix_v2.py pipeline/tests/test_agent_rules.py
PIPELINE_TEST_WORKERS=4 scripts/run_tests.sh fast
.venv/bin/python -I pipeline/results/summary_registry.py validate pipeline/results/orth_s1b_acqmix_v2/summary.json
.venv/bin/python -I scripts/preflight_branch.py
```

The budget arguments describe a future reviewed remote ceiling; CPU invocations spend
zero compute units. Full selection scoring can add `--scorecard` to run the existing
scorecard with compatible donors and Twin-Swap controls across four acquisition
coverage masks. The 30-molecule run is strictly an engineering smoke.


## Stage 1B Colab Pilot Run and Full 4-Mask `S_sel` Evaluation (`DROP`)

- **Training:** Colab L4 (`orth-acqmix-v2-p2`, `4.59 CU`, `6,000` steps, `pipeline/model_health.py PASS` across all 27 module groups — min relative L2 `0.0288`, `temperature = 2.158`, `entropy_weight = 1.326`, `cosine_weight = 0.643`, all 23 conditioning rows non-zero, `use_instrument_token = false`; see `pilot_model_health.json`).
- **Full `S_sel` Evaluation:** `2,052` molecules (`155,856` rows) scored on Colab T4 (`0.66 CU`, `5.25 CU` total spend, local parity max diff `4.7e-6`, `0` locked paths opened — see `pilot_s_sel_scorecard.json`). Evaluated across all four preregistered coverage masks (`all_s_sel`, `has_stepped_or_ladder`, `has_stepped`, `has_single_ce_ladder`) plus uncentered `S_raw`.
- **Results (`all_s_sel`, `S_corr`):**
  - Standalone: Enveda natural products `4.91%` log K, Public natural products `7.03%`, GNPS timsTOF stress `6.50%`, TIMS Bench plant standards `3.88%`, tautomer-clean close-isomer AUC `0.5989`.
  - Purity & Orthogonality: `P2 Twin-Swap PASS`, `P3 blind PASS`, `1 - R^2_nl(B_full) = 0.8452`, `1 - R^2_nl(B_neural) = 0.9199`, `d_eff: 2.83 -> 3.46`. (`P3 stereo` flagged 2/121,870 strained bicyclo[3.2.0] RDKit aromaticity roundtrip SMILES; `S_raw` passed `P3 stereo`.)
  - Axis C (`B_full` native union / `B_spec` native union / knockoff):
    - `all_s_sel`: `+0.000009 [-0.000028, +0.000046]` (`p = 0.333`) / `-0.000355` / knockoff `FAIL` (`-2e-6` vs `q95 = 0.00044`).
    - `has_stepped_or_ladder`: `-0.000001` / `-0.004486` / knockoff `FAIL`.
    - `has_stepped`: `+0.000000` (`S* = +0.000152`, `p = 0.374`) / `-0.001771` / knockoff `FAIL`.
    - `has_single_ce_ladder`: `-0.000097` / `-0.004935` / knockoff `FAIL`.
    - `diagnostic_S_raw_all_s_sel`: `+0.000000` / `+0.000029` / knockoff `FAIL`.
- **Verdict (`DROP`):** A scratch 8M fragment-mixture GINE/transformer simulator adds effectively zero residual deviance over `B_full` (which already contains the pretrained timsTOF `GLACIER v2` + `ICEBERG` forward simulators) across every coverage mask.
