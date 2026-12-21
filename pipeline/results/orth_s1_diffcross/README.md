# S1 Track A: F2-DiffCross-Measured, pre-GPU engineering (7 December 2026)

Status: **INFRA, ready for the pre-GPU review.** No GPU was allocated and no Colab command was run. Zero compute
units were spent. No rank-cutoff statistic (mean reciprocal rank, top-1, hit rate) was computed anywhere. No CASMI,
`sealed_1_3`, external-check or S_conf file was opened.

## What this branch adds

| File | Purpose |
|---|---|
| `pipeline/orth_diffcross/features.py` | Stereo-free molecular graphs, fragment masses (≤256 per molecule), peak preparation (top 64), conditioning vocabularies. |
| `pipeline/orth_diffcross/pack_builder.py` | Builds the compact training pack from the S0-2 close-isomer pairs, `combined.parquet` and the W13 pack, with a fail-closed audit. Also `build_synthetic_pack` for the unit tests. |
| `pipeline/orth_diffcross/model.py` | The DiffCross model (described below). |
| `pipeline/orth_diffcross/train.py` | The trainer: 50/50 slates and pairs, resumable checkpoints, CU projection and abort, model-health records. |
| `pipeline/orth_diffcross/score_s_sel.py` | Scores 100% of S_sel same-formula rows and runs `orthogonal_scorecard.evaluate_signal` with the P1, P2 and P3 controls and the exposure difference-in-differences. |
| `pipeline/orth_diffcross/colab_launch.py` | The Colab launcher (H100, then A100, then L4; guards; `--dry-run`). |
| `pipeline/tests/test_orth_diffcross.py` | 34 CPU unit tests. |
| `pack_manifest.json` (this folder) | The pack's counts, split, audit, input SHA-256 values and tarball SHA-256. |

`pipeline/isomer_rank/stage.py`, `pipeline/config.py`, `AGENTS.md`, `CURRENT.md` and `HISTORY.md` are unchanged.

## The training pack

The tarball is `build/orth_diffcross/pack_diffcross_v1.tar.gz` in this worktree: **16,800,573 bytes**, SHA-256
`7fb805b1f0e8187115da0ff234ad9141de19ad1cc061471c722c5ad5048b1192`. The build reads the S0-2 files
`close_isomer_pairs.parquet` and `pair_spectrum_rows.parquet` and checks their SHA-256 values and the SHA-256 of
`combined.parquet` against the S0-2 report before it starts. It took 186 s on 6 processes with a peak of 5.5 GiB.

- **Ban:** 15,953 keys (15,330 canonical and 623 plain first-block keys), as S0-2. `collect_banned_keys` was not called
  with `include_dev04=True`. 0 banned molecules in the pack.
- **Split:** the validation formulas are the 10% hash set unioned with the formulas of every S0-2 validation pair
  molecule: 11,123 formula keys (S0-2 reference: 11,110). The validation slates are drawn first. Any training molecule
  that shares a Murcko scaffold with a validation molecule is removed from the training pools and pairs. Overlap
  between training and validation is 0 for molecules, pair components, scaffolds, formulas and banned keys
  (asserted in the build, recorded in `overlap_asserts_train_vs_val`).
- **Molecules:** 17,328 (13,550 training, 3,778 validation). Fragment masses: mean 132.6, maximum 256 per molecule.
- **Spectra:** 56,446 measured spectra, top 64 peaks each. 8,772 are enveda-180 spectra.
- **Pairs:** CE-matched spectrum pairs of the S0-2 close-isomer pairs: 43,222 training and 10,383 validation
  (11,968 and 2,978 molecule pairs). 3,513 S0-2 training pairs moved out because of the unified formula split, and
  11,583 training spectrum pairs were dropped by the scaffold rule. The acyclic share in the training pairs is 0.517;
  the trainer caps acyclic pairs at 25% of each batch.
- **Slates:** answer-first random-pivot slates with K from 4 to 16. There are 24,704 training slates over 6,468
  answers and 1,000 validation slates. The answers are W13 training molecules with a measured, unbanned spectrum.
  The rivals come from the same formula, restricted to W13 training molecules that also have a measured spectrum
  (`--rival-pool train_measured`), so that neither "is a training molecule" nor "has a measured spectrum" separates
  the answer from its rivals.

### Blind audit of the slates

Within-slate AUC of each spectrum-blind feature for the answer against its rivals (2,000 slates per split; band
0.50 ± 0.03). Every required feature is inside the band. The build stops if any is outside.

| Feature | Training AUC (95% CI) | Validation AUC (95% CI) |
|---|---|---|
| Mean Tanimoto to the slate | 0.481 (0.467 to 0.496) | 0.479 (0.459 to 0.500) |
| Smallest differing-atom fraction | 0.505 (0.490 to 0.518) | 0.502 |
| Unique-fragment fraction (u_a) | 0.513 (0.501 to 0.526) | 0.516 |
| Is a W13 training molecule | 0.500 | 0.500 |
| Has a measured spectrum | 0.500 | 0.500 |

S0-2 found a training-molecule shortcut with AUC 0.622. Restricting the rival pool makes this AUC exactly 0.5.

## The model

- **Candidates:** a stereo-free graph (stereochemistry is removed before featurization, so stereoisomers get identical
  inputs and identical scores; tested exactly), encoded by 4 GINE layers.
- **Spectrum:** a raw peak encoder (m/z, m/z relative to the precursor, square root and log of intensity, neutral loss,
  Fourier features) with a sink token, conditioned on adduct, polarity, instrument class, CE kind and the normalized CE
  value. An `unknown` embedding replaces the CE value when it is missing. Every conditioning embedding has a non-zero
  gradient in a unit test, including its `unknown` row.
- **Fragment alignment:** for every peak and candidate, M[k,i] marks that candidate fragment i explains peak k at
  10 mDa or 15 ppm, and U[k,i] marks how unique that match is inside the slate. They enter the peak-to-candidate
  cross-attention as a per-head bias and as values.
- **Comparison:** a permutation-equivariant transformer across the candidates of one slate (equivariance is tested
  to 1e-5), then a linear head with a bounded temperature (0.05 to 5).
- **Spectrum-blind twin:** the same network with every peak masked. Its slate distribution is pulled to uniform by a
  KL term, so the head cannot score candidates without the spectrum.
- Gradient checkpointing is on for L4 and off for H100 and A100 (`--grad-checkpointing auto`).

## The trainer

Each batch is half slates and half pairs. The losses are slate cross-entropy, pair row-wise cross-entropy (each pair
gives two rows: spectrum A over {A, B} and spectrum B over {A, B}), a twin-swap margin on T = (s_A,A − s_A,B) +
(s_B,B − s_B,A), and the blind KL. Defaults: 1,400 steps, a checkpoint every 500 steps (weights, optimizer, scheduler,
random states and sampler cursor), seed 42, enveda-180-only answers capped at 25% of the slates of a batch.

The log lines have the form `step N/TOTAL loss=... X.XXXs/step elapsed=Ys ...` and parse with
`colab_job.parse_training_step_timings`. At step 100 of each segment and every 250 steps after it, the trainer calls
`project_cu_from_step_timings`. When the projection exceeds 1.25 times `--max-cu-budget`, the trainer saves a
checkpoint and exits with code 3. Every checkpoint writes `<ckpt>.record.json` for `pipeline/model_health.py`.

**CPU smoke run on the real pack** (width 64, 400 steps, 16 slates and 16 pairs per batch, 74 s): the validation
slate negative log-likelihood fell from the uniform value 1.450 to 1.275, the validation pair negative
log-likelihood is 0.648 (uniform 0.693), the mean twin margin is 1.00 with 66% of pairs positive, and the blind KL is
0.0000. `model_health.py` returns `PASS` on the step-400 record. These are smoke numbers, not results.

## The S_sel scorer

`score_s_sel.py` loads S_sel through `orthogonal_scorecard.load_dev04_universe(population="sel",
exclude_inspected=True)`, reads the `up_to_3_spectra` query spectra through the universe's opened-path manifest, and
scores every same-formula row. Each molecule's rows are cut into disjoint random slates of at most 16 rows under 2
deterministic partitions. Each slate is scored once per query spectrum. Slate logits are centred, and a row's score is
the mean over spectra and partitions. The controls are: P1, 5 acquisition-compatible foreign donors
(`build_compat_null_donors`); P2, the twin swap, with explicit `twin_scores`; P3, the spectrum-blind twin; and P3,
the stereo-stripped SMILES, featurized and scored again. For P2, every spectrum of a (dataset, formula) group is
scored against the same partition of the group's answer candidates, so a score that depends only on the candidate
gives T = 0 exactly (unit-tested). On the full S_sel population this covers all 616 twin pairs in 227 groups of at
most 12 candidates. The first version derived P2 from the per-molecule slates, where a candidate-only score gave a
non-zero T; the pre-GPU review caught this. `evaluate_signal` runs with `n_knockoffs=20` and `n_boot=2000`.

The exposure difference-in-differences compares rivals that were training positives (a training answer or a training
pair molecule) and rivals that were training negatives only against unseen rivals, within molecule and Tanimoto bin,
relative to the same shift of `flare_v2`, with a scaffold-cluster bootstrap. The JSON gives two gate readings: the
strict reading (PASS when the upper 95% bound is at most +0.10 z) and the S0-2 reading (FAIL when the whole interval
is above +0.10 z).

**CPU smoke run** with the 400-step smoke checkpoint on 10 molecules per dataset (39 molecules, 3,398 rows, without
`evaluate_signal`): 100% of the rows were scored, the stereo-stripped scores equal the real scores exactly on all
3,398 rows (2,465 of them have a different SMILES after stripping), the blind scores have a standard deviation of
0.003 against 1.01 for the real scores, and 0 locked paths were opened. The full run (155,856 rows; about 8 scoring
passes over about 50,000 slate-spectrum jobs each) should run on the GPU after training.

## The Colab launcher

`colab_launch.py` runs one `run_colab_job` call with H100 first and A100 and L4 as fallbacks. When no GPU can be
allocated, it waits 90 s and tries again, for up to 4 rounds. A failure after allocation is never retried. Before
every round it reads `colab usage` and refuses unless the balance minus 800 CU is at least the run's budget and fewer
than 6 sessions are active. The pack goes up through `upload_file_chunked` with a SHA-256 check, and the remote
command checks the SHA-256 again before it unpacks (exit code 91 on a mismatch). The trainer runs with `python -u`.
Checkpoints sync every 1,800 s. The default budget is 12 CU with a 2,400 s timeout (the worst case on an H100 is
12 CU), and the trainer's wall limit is 1,980 s so that outputs can download before the timeout.
`--dry-run` builds and checks the code tarball (which includes `pipeline/orth_diffcross/`) without calling `colab`.

Dry run: `.venv/bin/python -I pipeline/orth_diffcross/colab_launch.py -s s1-diffcross-pilot --dry-run` returns
`status: ok`, worst case 12.0 CU (H100 12.0, A100 8.0, L4 1.82).

## Open points for the reviewer

1. **Fewer training answers than the cap.** The builder allows 40,000 training answers, but only 6,468 W13 training
   molecules have a measured, unbanned spectrum and a same-formula pool that supports a slate of at least 4. Most
   slates have K = 4 (14,986 of 24,704). The pairs (43,222 training spectrum pairs) carry most of the signal.
2. **CE matching of pairs.** 13,672 spectrum pairs match on the exact CE value; 39,933 match because both CE values
   are missing. A pair where one spectrum has a CE and the other has none is never used.
3. **Enveda-180 share.** 48.5% of the slate-answer spectra are enveda-180 spectra, and 2,990 answers have only
   enveda-180 spectra. The pack keeps them all; the trainer caps them at 25% of the slates in a batch.
4. **Mean-Tanimoto AUC.** The training AUC is 0.481, inside the band, but its lower 95% bound (0.467) is just below
   0.47. An exact reweighting of the pivot draw could centre it; it was not needed to pass the band.
5. **Exposure.** In the S_sel smoke run, 10 of 3,349 rivals were training positives of this pack and no S_sel answer
   was in the pack. The full run will show whether there are enough exposed rivals for a useful interval.

## Reproduce

```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/orth_diffcross/pack_builder.py   # about 3 minutes
.venv/bin/python -I -m pytest pipeline/tests/test_orth_diffcross.py -q
.venv/bin/python -I pipeline/orth_diffcross/colab_launch.py -s s1-diffcross-pilot --dry-run
```


## Pilot Outcome (DROP)

- **Compute spent:** 0.52 CU on Colab L4 (`orth-diffcross-p1`, 1,400 steps, 708.6 s session / 176.3 s training; zero locked paths opened).
- **Model health (`pilot_model_health.record.json`):** `PASS` (`model_health.py`, all 12 modules adapted >= 1% relative L2, `tau = 1.000`).
- **Full `S_sel` Scorecard (`pilot_s_sel_scorecard.json`, 2,052 molecules, 155,856 same-formula rows, `up_to_3_spectra`):**
  - **Purity & Orthogonality:** `P2` Twin-Swap `public_np_0_4` = `+1.6787 [+1.1269, +2.2566]` (`76.6%` positive, `PASS`), `P3` spectrum-blind AUC = `0.5048` (`PASS`), `P3` stereo invariance `max_abs_diff = 0.0` (`PASS`), training-positive exposure DiD vs `flare_v2` = `-0.0189 z [-0.2291, +0.2187]` (`S0-2` rule `PASS`), `1 - R²_nl(B_full) = 0.7094`, `1 - R²_nl(B_neural) = 0.8902`.
  - **Axis C Pilot Gate (FAIL -> DROP):** Standalone `ΔNLL_sameF` = `+0.1720` (`4.60% log K` Enveda, `3.28% log K` Public NP; tautomer-clean close-isomer macro AUC `0.5965`). Incremental `ΔNLL_⊥` on `B_full` (union, native, `NP_eq`) = **`-0.000234 [-0.002536, +0.002052]`** (Enveda `+0.000367`, Public NP `-0.000835`, GNPS `+0.000192`, TIMS Bench `-0.000921`); `B_spec` = `+0.000002 [-0.000001, +0.000006]`; `P1` spectrum-centered `S*` on `B_full` = `-0.000471 [-0.001077, -0.000025]` (`FAIL`); 20-knockoff test `FAIL`.
- **Conclusion:** Cold-start small comparative GINE trained on 6,468 measured close-isomer slate answers produces an ultra-pure, genuinely orthogonal spectral signal (`P2` 76.6%, `1 - R²_nl = 0.71`), but saturates at ~4% `log K` standalone explanatory power, too weak to earn positive conditional likelihood gain beyond the existing 9-channel basis `B_full`. Stopped at Pilot Gate (`DROP`); zero further GPU compute allocated.
