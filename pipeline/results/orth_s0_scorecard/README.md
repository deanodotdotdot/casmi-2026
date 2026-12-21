# S0-0: orthogonal scorecard harness and its baseline calibration

**Verdict: INFRA.** The harness `pipeline/evaluation/orthogonal_scorecard.py` is built, tested and calibrated on the 10
existing channels. It is the shared yardstick for S0-1..S0-4 and Stage 1. No rank-cutoff statistic is computed
anywhere. Cost: 0.0 CU, local CPU only.

## What the harness measures

A new candidate score S is judged on dev04 folds 0-4, inside **same-formula choice sets**: the shortlist rows that share
the answer's formula, for molecules whose answer is in the shortlist and whose set has at least 2 rows.

- **Axis A, explanatory power (diagnostic).** These are:
  - the out-of-fold same-formula conditional log-loss gain (nats and % of log K);
  - the close-isomer pairwise AUC (Morgan radius 2, 2,048 bits, Tanimoto ≥ 0.50), with tautomer-flagged pairs removed,
    broken down by edit type;
  - three purity controls:
    - P1 is the spectrum-centered score S*, computed with acquisition-matched foreign-spectrum donors (same dataset,
      fold, polarity, primary adduct class and CE kind; |Δm| ≤ 15 Da; R = 5; unmatched queries are listed).
    - P2 is the twin-swap statistic T(A,B) = S(A|s_A) + S(B|s_B) − S(A|s_B) − S(B|s_A), gated on Public NP; fewer than
      20 pairs gives INCONCLUSIVE_LOW_SUPPORT.
    - P3 has two parts: a spectrum-blind score, and a per-candidate stereo-invariance check, which can be
      harness-driven with `stereo_scores="strip"`.
- **Axis B, orthogonality (descriptive only).** These are: error agreement with each basis channel (Cohen's kappa);
  1 − R² of S against B_full and against B_neural, from a nested out-of-fold HGB and MLP regression; a replacement test
  (B_full minus channel j, plus S); the effective rank (participation ratio and Shannon rank, eigenvalues unclipped);
  and the error-rescue rate minus the clone's rate.
- **Axis C, the only decisive gate.** It is the paired per-molecule gain ΔNLL_⊥ = NLL(Ref) − NLL(Ref + S).
  - It is computed against two references. Ref = B_full is the union of a linear conditional logit over the 9 B_full
    channels and a nonlinear basis-only scorer (HGB + 2-layer MLP), with the database prior as a fixed offset
    (coefficient 1, never refitted). Ref = B_spec is the same over the 8 spectral channels, without the prior.
  - It is computed on two scales: native (centered within the set, no clipping) and within-set rank-normal.
  - All weights are ≥ 0.
  - Every supervised step is fit on the 4 other folds. The nonlinear scorer is stacked from inner 4-fold out-of-fold
    predictions.
  - The primary population is NP_eq = 0.5 × Enveda natural products + 0.5 × Public natural products. GNPS timsTOF
    stress (≥ −0.002) and TIMS Bench plant standards (the upper interval bound must not be below 0) are no-harm guards.
  - Intervals come from a scaffold_group_id-clustered bootstrap (2,000 replicates), with component_id as the secondary
    clustering.
  - S must also beat the 95th percentile of 20 matched-variance knockoffs, ĝ_nl(B_full) + ε.
- **The gate is fail-closed.** `gate_stage0.go` needs every Axis C check AND P1, P2 and P3 all at PASS. A control that
  was not run is INCONCLUSIVE_UNCHECKED and blocks `go`. `apply_holm_gate` adds the Holm-Bonferroni step across
  families. `axis_c_go` reports Axis C alone.
- **Data locks.** Every read goes through `OpenedPathManifest`. It refuses any path containing `casmi` or
  `sealed_1_3`, and any path outside the allowlisted roots. It records each opened file with its size and SHA-256; the
  audit counts are computed from those records.
  - The split metadata is read first. With `population="sel"`, every later read is predicate-filtered to S_sel
    molecule ids, so S_conf is never loaded.
  - Channel files are joined on exact `(dataset, molecule_id, key, orig_row)` keys. The T07 file has 392,505 rows
    against 396,292 in the cube.

## Baseline (S_sel, 2,052 molecules, 155,856 same-formula rows)

Population: S_sel, the 70% split by `sha256("orth_split_v1|" + component_id)`, without the 8 inspected Enveda
molecules. It holds 105 Enveda, 10 TIMS Bench, 572 Public NP and 1,365 GNPS molecules.

Fold audit: 0 component_ids cross folds. 159 of 1,024 scaffold groups cross folds, so the intervals are conditional on
the fixed upstream backbones.

Close-isomer pairs: there are 14,718, of which 730 are flagged as tautomer pairs (375 exact, 355 tautomer-confounded),
leaving 13,988 clean. No rival is identical to the answer after stereo removal (0 excluded).

The table below tests each channel leave-one-channel-out: the channel is removed from every basis and tested as S, so
testing H1 keeps H2. Values are ΔNLL_⊥ in nats on NP_eq, as point [scaffold 95% interval].

| Signal | vs B_full, native | vs B_full, rank-normal | vs B_spec, native | Knockoff q95 / pass | Holm p | axis_c_go |
|---|---|---|---|---|---|---|
| glacier_v2_bf | +0.1341 [+0.0940, +0.1814] | +0.1457 | +0.2363 [+0.1840, +0.2868] | 0.0014 / yes | 0.0045 | yes |
| raw_ana | +0.1125 [+0.0688, +0.1561] | +0.1035 | +0.2886 [+0.2203, +0.3583] | 0.0011 / yes | 0.0045 | yes |
| w13_t07_h2 | +0.0214 [+0.0054, +0.0399] | +0.0105 | +0.0885 [+0.0547, +0.1255] | 0.0024 / yes | 0.0210 | no ¹ |
| ranker_ens4 | +0.0051 [−0.0048, +0.0139] | +0.0115 | +0.0045 [−0.0035, +0.0112] | 0.0021 / yes | 0.6997 | no |
| flare_v2 | +0.0024 [−0.0022, +0.0070] | +0.0035 | +0.0046 [+0.0003, +0.0088] | 0.0002 / yes | 0.6997 | no |
| raw_frag_v2 | +0.0001 [−0.0004, +0.0008] | +0.0012 | −0.0000 | 0.0014 / no | 1.0 | no |
| w13_t07_h1 | −0.0001 [−0.0005, +0.0003] | +0.0014 | −0.0012 | 0.0007 / yes | 1.0 | no |
| flare_v1 | −0.0003 [−0.0005, −0.0001] | −0.0003 | +0.0000 | 0.0003 / no | 1.0 | no |
| lib_noref_t1a | +0.0000 [+0.0000, +0.0000] | 0.0000 | +0.0000 | 0.0001 / no | 0.1379 | no |
| DUP(H2) control | −0.000003 [−0.000014, +0.000007] | +0.000005 | −0.000023 | 0.000006 / no | — | no |
| clone cos_B_ema control | −0.000000 [−0.000002, +0.000001] | −0.000000 | +0.000001 | 0.00047 / no | — | no |

¹ w13_t07_h2 fails only one Axis C check: on the rank-normal scale its NP_eq gain is +0.0105 [−0.0090, +0.0299], so the interval reaches below 0. Every other
check passes, including the GNPS guard (+0.081) and B_spec (+0.088). The per-check results for every signal are in
`signals[...]["gate_stage0"]["axis_c_checks"]` in the JSON.

No existing channel reaches `go`. P1 and P3 cannot be computed from the cube, because that needs rescoring with
foreign or empty spectra, so for these channels they are INCONCLUSIVE_UNCHECKED and the fail-closed gate blocks `go`.
This is the intended behavior.

**Calibration checks.**

- The duplicate control DUP(H2) and the held-out single-checkpoint clone (cos_B_ema against a B_full that contains
  ranker_ens4) both score about 0 (|ΔNLL| ≤ 0.00003 nats), and both fail the knockoff gate.
- flare_v1 is redundant given flare_v2 (−0.0003 nats).
- The scaffold-clustered SE on NP_eq ranges from 0.000005 (duplicate) to 0.0224 (glacier).

**Prior (frozen offset; Axis A and purity controls only).** The prior is spectrum-blind, and the controls catch it:

- Standalone same-formula ΔNLL on NP_eq is 1.523 nats.
- P1: S* is exactly 0 on every matched row.
- P2: T is exactly 0 (FAIL).
- P3: the spectrum-blind close-isomer AUC is 0.82 (FAIL).

**lib_noref_t1a** gains exactly 0. In S_sel it is finite on 5,574 rows and on no answer row: it is a no-reference
library channel, so the answer's own structure is excluded by construction. It can only add evidence for rivals, and a
weight held ≥ 0 sets it to 0.

**Effective rank of B_neural** (6 channels): participation ratio 2.83, Shannon effective rank 3.82, smallest
eigenvalue 0.088.

**P1 donors:** 1,221 of 2,052 query molecules have the full 5 donors, 361 have fewer, and 470 are unmatched (311 of
them in Public NP). The 15 Da bound is never relaxed.

**P2 support:** Public NP has 124 twin pairs over 157 molecules, of which 77 are supported for cube channels (where the
rival key is present in the other molecule's set). Enveda has 1 pair, so it is INCONCLUSIVE_LOW_SUPPORT.

## Provenance and caveats

- **Query tiers.** The cube channels and the acquisition metadata use `up_to_3_spectra`. The saved T07 W13-C1
  channels (`w13_t07_h1`, `w13_t07_h2`) were scored on `up_to_16_spectra` (board posts #19, #20, #22), so in B_full
  they see more spectra than the cube channels.
- **Commits.** The per-signal parts were computed at commit `df55e22b`; the universe part was computed at `94224bfe`.
  The later commits changed four things:
  - The gate logic. It is recomputed at merge from the stored per-signal results.
  - The exclusion of same-structure rivals. It excludes 0 pairs on S_sel, so it has no effect.
  - The exclusion-form fold counts.
  - The `stereo_scores="strip"` mode.

  None of these change a stored number.
- **Opened paths.** 18 files were opened, 0 of them locked. The list is in `opened_paths` in the JSON.
- **Population.** S_conf was never loaded. The 8 inspected Enveda molecules are outside this population. Their two
  tautomer cases (ev-083fcd23cc8c93a5 keto/enol, ev-2380823eb4c738cc lactam/lactim + regio) are pinned in the tests.

## Reproduce

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py list \
  | xargs -P 4 -I{} nice -n 10 .venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py part --signal {}
.venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py merge --parts-commit '*=<commit>'
```

Each part takes about 5 minutes on one core with RSS ≤ 1.2 GB. The whole run takes about 25 minutes with 4 processes.

## Using the harness

```python
from pipeline.evaluation import orthogonal_scorecard as OS
U = OS.load_dev04_universe(population="sel", exclude_inspected=True)   # S_conf never loaded
sc = OS.Scorecard(U, log=print)                                         # caches the nonlinear references
res = OS.evaluate_signal(sc, signal, name="my_probe",
                         null_scores=..., blind_scores=..., stereo_scores="strip",
                         coverage_mask=None, n_knockoffs=20, n_boot=2000)
res["gate_stage0"]       # fail-closed; then OS.apply_holm_gate({...}) across families
```

A `signal` is one of three things:
- a frame keyed on `(dataset, molecule_id, key, orig_row)` with a column `score`;
- an array with one value per row;
- a callable `signal(outer_fold, train_rows, test_rows) -> (train_scores, test_scores)`, which must return inner
  out-of-fold train scores.

A sibling channel joins the bases through `additional_channels` in `pipeline/evaluation/basis_registry.json`.
