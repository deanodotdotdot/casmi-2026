# 3D conformer and bond-strength features in the ranker (exp-w5-conformer-bde, Deep Research idea #28)

## Status

**Phase 1 in progress (CPU only). No GPU allocated, no model read on any evaluation dataset, no CASMI file read.**

- Done: Phase 0 (the cost of the 3D features, below); the feature module and the residual branch
  (`pipeline/isomer_rank/conformer_bde.py`); the scripts of the pack, the cube features, the trainer, the Colab launcher
  and the evaluation; a smoke pack (3,000 structures) whose leakage audit found 7 validation molecules that are answers
  of the development datasets (outside the dev04 cube): the pack builder now drops them from validation, and it exits
  non-zero when any audit count is not 0.
- Running: the full training pack (`prepare_pack.py`, 150,000 structures, 3 processes: the box's load is above 20,
  so the printed CPU budget applies, not 8 cores).
- Paused: the cube's 3D features (`cube_features.py`), 70,000 of 264,360 SMILES done in resumable shards. They are
  needed only after the GPU run; the pack comes first.
- Next: tests, the CPU learning-rate probe on the real model, the CPU smoke run of the whole path, then
  "READY FOR PRE-RUN REVIEW".

## Hypothesis

Ranker B's structure tower sees a 2D Morgan count fingerprint. Two isomers of one formula often share most of their
fingerprint bits but differ in shape (ring strain, folding, which bonds are weak). A small branch that reads features
of a 3D conformer (ETKDGv3, then MMFF94s) and of the bond strengths (MMFF94s bond-stretch force constants as a stand-in
for bond dissociation energies) could move each candidate's structure vector so that the right isomer scores higher.
The weak area is `np_cho` (natural products of C, H and O only), where same-formula isomers are most numerous.

### My prediction, written before any read

The residual changes one of the four ens4 checkpoints only. exp-w5-prepool-multispec measured that about 0.13 of a
gain in the ranker's own term reaches the locked stack. My point estimates on dev04, noref: **np_cho +0.001** with the
weights locked (I expect between -0.002 and +0.004), **+0.002** with the spectral weights refit (between -0.002 and
+0.007); Enveda natural products and TIMS Bench plant standards within +-0.003 of zero. The chance that the Track 3 gate
passes (np_cho >= +0.020 with its interval above 0): about 3%. The coordinator's prediction: +0.000 to +0.004 locked, up
to +0.008 refit.

## Design

- **Features** (`conformer_bde.featurize`, 131 numbers, `FEATURE_VERSION conformer_bde/v1`): the SMILES with stereo
  removed (so a candidate's stereo label cannot be a shortcut: the cube's answers carry stereo in 0.7% of rows, its
  candidates in 36%), one ETKDGv3 conformer (seed 20261202, one thread, 4 s per attempt, a second attempt from random
  coordinates), MMFF94s (at most 100 steps). Then: radial basis of the 3D distances of atom pairs three or more bonds
  apart, by pair class (C-C, C-X, X-X); folding (3D distance per bond of path); torsion angles of rotatable bonds;
  ring pucker (Cremer-Pople amplitude, chair share); MMFF94s bond-stretch force constants (a histogram, the weakest
  bonds); the MMFF94s energy terms; shape (radius of gyration, principal moments). A molecule whose conformer fails
  gets the branch's learned `unknown` row.
- **The residual** (`ConformerBranch`, 0.86M parameters): `t' = normalize(p + ||p|| * g(x))`, with `p` ranker B's
  structure vector before its normalisation and `g`'s last layer initialised to zero, so at step 0 the scores are B's
  bit for bit. Ranker B is frozen whole; only the branch learns. A checkpoint carries the flag `conformer_bde`; a ranker
  checkpoint without it loads and scores as before (no shipped file changes).
- **ALFABET is not used.** It is MIT-licensed, but it pins scikit-learn 0.24.2, needs TensorFlow through `nfp` and
  downloads its weights at run time; its last release is from 2022. Installing it would take a separate environment;
  the brief said it must not block. The MMFF94s force constants stand in for it. ALFABET is not in `other_data.md`.
- **Training** (`train_conformer_bde.py`, one GPU job): B's spectrum and structure towers run once over the pack (float32,
  TF32 off, as the shipped scorer); hard decoys are mined under B (same formula); cross-entropy with B's own
  temperature over the answer and 31 decoys; half real, half simulated spectra per batch (the simulated diversity is
  kept); 5% of the candidates get the `unknown` row; EMA 0.999. Validation: the pack's real molecules that ranker B never
  trained on (inside B's validation split, bound checked), less any answer of the development datasets.
- **Health gates** (`conformer_bde.health`): every tensor meant to adapt moves at least 1% (the zero-initialised layer:
  at least 1% of the norm of a default initialisation of its shape); the `unknown` row moves at least 1%. No learnable
  scalar exists (the temperature is B's, fixed). The primary checkpoint is the best EMA among the validations whose EMA
  passes the gates; a run with none fails with a non-zero exit.

## Phase 0: the cost of the features

`phase0_cost.py` -> `phase0_cost.json` (measured with MMFF at 200 steps; the final setting is 100 steps, which saves
15 to 35 ms a molecule; the file will be written again with the final setting). Per molecule, one core:

| Sample | Median ms | 95th pct ms | Max ms | Mean ms | Features used |
|---|---:|---:|---:|---:|---:|
| Pack, real | 40 | 550 | 1,935 | 103 | 100% |
| Pack, real CHO | 84 | 917 | 2,031 | 240 | 100% |
| Pack, simulated | 43 | 527 | 2,079 | 117 | 100% |
| Pack, pool decoys | 40 | 231 | 759 | 73 | 100% |
| Cube, NP candidates | 40 | 259 | 8,132 | 82 | 99.7% |
| Cube, GNPS candidates | 56 | 164 | 8,011 | 87 | 99.8% |

Parallel efficiency 0.91. Counts: the shared pack holds 3,128,890 structures (11.7 h on 8 cores: too many, hence a
budget of 150,000); the cube's development shortlist holds 264,360 distinct SMILES (0.84 h on 8 cores); production
would add about 36,525 distinct top-100 candidates for the placeholder test, about 14 minutes on Kaggle's 4 CPUs
(not measured there). Measured since, under a load of 23 to 32: the smoke pack ran at 0.16 s of CPU a structure;
the cube at about 0.07 s.

## The graveyard's rules, and how this experiment keeps them

- refit collapse / `wave2-listnet` / the 18 November board fall: no prior, formula, library or fragment weight is
  refit; the refit reading frees only the four spectral weights, each >= 0, with the spectral variance locked.
- meta-rerankers' parity: the zero branch reproduces B bit for bit (a test and the evaluation's bit-exact check).
- `flare-v3-stereo`: stereo is removed before the features.
- `v31-clean-retrain`: a fall on Enveda natural products or TIMS Bench plant standards fails the gate.
- `hard-cho-real-only-finetune`: half of every batch is simulated.
- `flare-cross-v2`, `subformula-from-scratch-mlp`: B is frozen; the branch is a residual inside the pretrained ranker.
- `regime-combiner-reweight`: no combiner reweighting by regime.
- `glacier-v2-peak-physics`: the 3D shape is a new source of evidence, not a re-weighting of the old one.

## The decision rule (fixed before any read)

`eval_conformer_cube.py`, DECISION and REFIT. Primary reading (weights locked): `judge.py cube --tier dev04`, baseline
and preset `wave_d_s4_t1a`, modes noref, twins, nolib; channel `conf_ens4` (every ens4 column moved by delta in its own
standard deviations, then the shipped zscore_mean). The Track 3 gate: the judge's KEEP, np_cho >= +0.020 with its 95%
interval above 0, np_chno >= -0.005, no fall on enveda_0_4 or timsbench (noref), the control channel reading exactly 0,
every slice present (a missing slice fails its check), and the checkpoint's health gates. Second reading: the four
spectral weights of combiner_v2 refit out of fold on folds 0-4, "refit with the new ranker term" against "refit with the
shipped ranker", the same thresholds; the control refit must equal the shipped refit bit for bit. Both readings report
the paired difference and its 95% interval on np_cho, np_0_4, enveda_0_4, timsbench, np_chno and dev_pubchem_only.

## Where the brief and the box disagree

- The brief places the residual "inside pretrained `s3_arm3` + DreaMS". In the shipped stack, ens4's structure towers
  are Morgan-fingerprint MLPs; `s3_arm3` is GLACIER v1's forward simulator (a Graphormer), not a ranker tower. The
  residual sits on ranker B's fingerprint tower, B's DreaMS spectrum tower frozen.
- The "814k" set: the shared pack (build/track3_train_pack_glacier_v1) holds GLACIER v1 simulations of 795k of its
  structures; the 814k files themselves are not on the box.
- The shared pack has no `manifest.json`; its `INSTALLED.json` holds the SHA-256 of every file, and the pack builder
  checks them all.
- The pack's real molecules all have `in_coconut` False.

## Files

| File | What it is |
|---|---|
| `phase0_cost.py`, `phase0_cost.json` | Phase 0 |
| `prepare_pack.py` | the training pack and `leakage_audit.json` |
| `cube_features.py` | the 3D features of the cube's development shortlist |
| `train_conformer_bde.py` | the trainer (cache, then training), GPU or CPU |
| `colab_conformer_bde.py` | the Colab launcher (`--mode plan` calls no `colab`) |
| `eval_conformer_cube.py` | the bit-exact check, the cube read and both readings |
