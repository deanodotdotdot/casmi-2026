# Wave 15 Stage 1: MA-1A-Lite pre-GPU engineering (W13-C1 multi-view warm start)

**Status: INFRA, round 5 (R5), ready for the pre-GPU review.** This is engineering only. The implementer used 0 CU,
made 0 Colab calls and 0 Kaggle uploads, and opened 0 CASMI files (see "Disclosure" below for one name listing). No
GPU training has run. No reading of the trained model exists yet. R2 fixed the 11 items of the round-1 reviews (Astra
#119, Fable #121, coordinator #122). R3 fixed the round-2 reviews (Astra #127, Fable #130, coordinator #129 and #131)
and passed both reviews (#137, #139). The coordinator's first probe launch on R3 stopped after 67.6 s, before
training, at the private Kaggle pull (ledger: 0.0513 CU). R4 added the upload fallback and the setup script (#141).
R5 bounds the whole launch, allocation to stop, by the cap (Astra #145, Fable #147, coordinator #149).

## Hypothesis (to be tested after the reviewer's PASS)

Warm-starting the shipped W13-C1 v2 checkpoint and training it on molecule groups of 1 to 4 spectra could make
W13-C1 use dual-polarity, multi-adduct and multi-energy evidence. The training is 2,400 steps on one L4. The model
pools the spectra with learned, quality-gated view weights and adds a scalar for spectrum yield and unassigned
intensity. The result should be a channel that is less correlated with GLACIER v2, FLARE v1/v2 and the ranker ens4.
That would raise the stacked score on Enveda natural products and TIMS Bench plant standards.

## What was built

All new behaviour is behind checkpoint metadata flags that default to False. Old checkpoints therefore load and
score bit for bit as before: on the shipped v2 checkpoint, `max_abs_diff == 0.0` against `main`'s `model.py` and
`scorer.py`.

| Part | Files | Flag |
| --- | --- | --- |
| Spectrum-yield and unassigned-intensity conditioning (5 scalars: yield, unassigned TIC, log1p peaks, CE, CE unknown) | `pipeline/subformula_ranker/multiview.py`, `pipeline/subformula_ranker/model.py` | `use_sy_conditioning` |
| Dual-gate view-quality pooler (`w_fp`, `w_h2`; `tau_fp`, `tau_h2` clamped to [0.2, 5.0]; exactly 1.0 for one view; near uniform at init), in training and in the live scorer | `pipeline/subformula_ranker/multiview.py`, `pipeline/subformula_ranker/scorer.py` | `use_view_quality_pooler` |
| Graphormer per-layer gradient checkpointing (separate flag, because v2's saved `grad_checkpointing=True` covers the spectrum layers only) | `pipeline/subformula_ranker/multiview.py` | `graphormer_grad_checkpointing` |
| Declared clamp bounds and expected modules/scalars in the health gate | `pipeline/model_health.py` | n/a |
| Multi-view data: MA-0B exclusion mask (1,311 `mol_idx`) on positives and hard negatives, small-slate fallback, T25 `[M+Na]+` rows only (`already_styled`) with the pack's own `[M+Na]+` PG-02 subformula dropout (0.46, read from the parquet metadata `pg02_adduct_dropout_json`; simulated rows keep 0.20), `--real-only`, G=16, V in {1..4} with probabilities (0.20, 0.35, 0.30, 0.15), diverse views, view masks, resumable sampler. A missing hard-negative file or simulable mask raises `FileNotFoundError`. | `pipeline/subformula_ranker/multiview_data.py`, `pipeline/subformula_ranker/w13_ma0b_excluded_mol_idx.json` | n/a |
| Trainer: strict allowlisted warm start, six-term loss, four learning-rate groups, warmup 200 then cosine, EMA 0.995, K=4 then K=8 from step 1,201, grad_accum 8, full resumable checkpoints every 500 steps, CU auto-abort at the first check of each segment and at K-ramp + 50, `--check-data-only` (0 CU) | `pipeline/subformula_ranker/train_multiview.py` | n/a |
| Colab launcher (only `--dry-run` was run) | `pipeline/results/w15_ma1a_lite/launch_ma1a_probe_and_lite.py` | n/a |
| Evaluation on folds 0-4 (to run after training), its read guard, and the shipped W13-C1 blend as a judge hook | `pipeline/results/w15_ma1a_lite/eval_ma1a_orthogonality.py`, `read_guard.py`, `w13c1_blend_hook.py` | n/a |
| 0-CU real-pack verification record | `pipeline/results/w15_ma1a_lite/verify_real_packs.py`, `real_pack_check.json` | n/a |
| Exclusion export (SHA-checked against the MA-0B allowlist `e3ec4742...e7b2`) | `pipeline/results/w15_ma1a_lite/export_ma0b_exclusions.py` | n/a |
| Tests | `pipeline/tests/test_w15_ma1a_lite.py` | n/a |

`train.py`, `data.py`, `tokenizer.py`, `pipeline/isomer_rank/stage.py` (896 lines) and `pipeline/config.py`
(984 lines) are unchanged.

### Loss

`L = 0.65 mol_h2_sf + 0.35 view_h2_sf + 0.65 mol_fp_bce + 0.35 view_fp_bce + 0.15 mol_global_infonce + 0.10 cross_view_align`

The losses, MaxSim and global scores, the pooler and the alignment run in fp32 with autocast off, on `.float()`
inputs; only the encoders run under bf16 autocast (unit test: score dtype is fp32 under bf16 autocast).
The molecule terms use the pooled views. The view terms score each spectrum alone. The global InfoNCE term uses a
memory bank of 256 molecules and masks bank entries of the same molecule. The cross-view alignment is a supervised
contrastive loss at temperature 0.10 over views of the same molecule.

### Compute guards (launcher and trainer)

- One L4 only: `gpu="L4"`, no fallback GPU, and the launcher checks `plan["gpus"] == ["L4"]`. The sessions are
  `w15-ma1a-probe` and `w15-ma1a-lite` (`-realonly` suffix for `--real-only`), and `colab stop -s <name>` runs in
  `finally`.
- The data comes from the static Kaggle packs `mass-spec-w13-unified-timstof-pack` and
  `mass-spec-w14-t25-iceberg-alkali-pack` (owner `deanodotdotdot`). Both are private, and a stock Colab VM has no
  Kaggle credentials, so the first probe launch (R3, 67.6 s, 0.0513 CU in the ledger) stopped at the pull. Since R5
  no pull is tried by default (`--try-kaggle-pull` tries it first): every file in the local `INSTALLED.json` is
  chunk-uploaded from the installed pack and SHA-256 checked (W13 pack 2.21 GB, T25 pack 0.12 GB). A `--real-only`
  run sends only the W13 pack.
- The remote setup script (R4) makes the folders, unpacks the code, pip-installs whichever of rdkit, numba and
  pyarrow is missing (stock Colab has no rdkit) and requires the tokenizer's numba JIT (`_HAS_NUMBA`), as the
  W13-C1 trainer's launcher did.
- **Allocation-to-stop bound (R5).** The cap's remaining time, `(cap - ledger CU - 0.002) / 2.73 CU/h`, is split
  into the startup deadline, the job timeout, the poll's 180 s grace (`poll_remote_job`'s default) and 120 s for the
  downloads and the stop. The job timeout is the mode's segment, shortened so the startup keeps at least 600 s; the
  startup deadline gets the rest. Startup is everything from entering the session (before allocation) until
  `launch_detached` returns: allocation, the code, pack, weight, mask and banned-file uploads, and the setup script.
  A `StartupDeadline` wraps the session's `colab` commands. Each command's local timeout is cut to the startup time
  left. Once no time is left, that command and every later one raises `StartupDeadlineExceeded` on entry. It is not
  a `RuntimeError`, so `colab_client` does not retry it. The `stop`, `usage` and `sessions` commands are exempt, and
  the deadline ends after `launch_detached`. On a startup abort no training starts, the VM is stopped and the
  launcher exits 7: **stop and report** to the coordinator (never a new session folder to get round a cap). The CU
  buffer handed to `colab_job`'s own cap check is the startup + grace + teardown time in CU, rounded down.

  | Launch | ledger before | job timeout (trainer wall) | startup deadline | allocation to stop, worst case |
  | --- | --- | --- | --- | --- |
  | probe (cap 1.5 CU) | 0.0513 CU (the failed first launch) | 600 s (540 s) | 1,007 s | 1.497 CU |
  | lite, first segment (cap 12.0 CU) | 0 | 14,400 s (13,800 s) | 1,121 s | 11.998 CU |
  | lite, resume after 8.4999 CU | 8.4999 CU | 3,712 s (3,112 s) | 600 s | 11.997 CU |

  With 1,007 s of startup, the probe's 2.33 GB upload succeeds at about 2.5 MB/s or faster.
- **Probe:** 25 steps, V=4 and K=8 forced, on the 256 heaviest allowed molecules that really have at least 4
  distinct views (the attainable worst case; on the real packs: heavy atoms 70 to 100, median 79.5, all from
  real non-180 eV spectra). Timeout 600 s (the trainer stops at 540 s; its wall includes data loading).
  **Cap: `--cu-hard-cap 1.5` CU everywhere** (launcher, trainer, this README, the summary; raised from 1.0 by the
  coordinator in #149); the expected cost is about 0.3 to 0.5 CU and the allocation-to-stop worst case is 1.497 CU
  (table above). One CU check runs at step 20. Exit codes: 0 only when all 25 steps ran AND peak VRAM stayed under 20 GB; 4 when VRAM
  reached 20 GB; 5 when the probe stopped early. `probe_report.json` holds the relative L2 movement of every
  parameter group, for the raw AND the EMA weights, at the last step reached (25 for a completed probe), plus
  `conditioner_pretrained`: the conditioner group without the new `sy_proj` weights. The coordinator inspects it
  before the lite run. The probe runs inside the 200-step warmup (learning rate at most 12.5% of the base rate at
  step 25) and the EMA lags, so its movement must be extrapolated, not compared with 1% directly.
- **Lite:** 2,400 steps, 12.0 CU cumulative cap over all segments (per session folder: a `--real-only` run has its
  own ledger and cap). The first segment's allocation-to-stop worst case is 11.998 CU (table above). Checkpoints
  sync every 1,800 s.
- **Multi-segment resume:** `--resume-from <resume_state.pt or its folder>` uploads that file and passes `--resume`.
  The segment timeout is sized from the budget left in the session's CU ledger by the allocation-to-stop bound
  above (the 0.002 CU margin covers `colab_client`'s rounding of the worst case to 3 decimals, tested at ledgers of
  8.4991 and 8.4999 CU); the launcher refuses a segment shorter than 1,800 s. Step timings are kept across resumes.
- **CU checks per segment.** Each segment owes a first check (after `--cu-check-step` steps timed in it) and a K=8
  check (after `--cu-ramp-check-offset` K=8 steps timed in it). A check counts as done only when it returned a
  projection; otherwise it is retried at the next step. A first check that lands in the K=8 phase is timed on that
  segment's K=8 lines and also discharges the K=8 check (the resume-at-1,150 case of review #127 is now a test).
- The trainer projects billed CU (K=8 assumed 1.35 times as costly as K=4, 360 s setup per segment at 2.73 CU/h).
  It aborts and saves a full checkpoint (exit 3) when the projection is over `--cu-hard-cap`, OR when the steps left
  cannot finish inside this segment's wall (`cannot_finish_in_segment`, e.g. a 11.4-12 CU projection).
- A segment that stops on its wall or step limit ends with `wall_stop_incomplete` / `segment_stop_incomplete`
  (exit 5), never `completed`.
- **After the job** the launcher reads the files downloaded in this launch (older files never count), also when the
  remote trainer exited non-zero: `colab_job` downloads the files, stops the VM and re-raises the remote exit, and the
  launcher catches that error and still runs its checks. It runs `model_health.check_record` locally on BOTH
  `last.record.json` and `last_ema.record.json`. Launcher exit codes: 0 only for a completed run with both records
  healthy (probe: completed and VRAM under the limit); 5 incomplete (with the resume command for lite); 6 completed
  but a health failure; 4 probe VRAM. An error before any training (no fresh `train_summary.json`) propagates.
- The launcher downloads only the files each mode always writes (probe: summary, probe report, data check; lite:
  raw and EMA weights and records, resume state, summary, data check), so a run never ends in `download_error`.
- **A real launch needs all of:** `--confirm-gpu-spend`; a `--reviewer-pass-record` that is JSON with
  `reviewed_sha` equal to the FULL 40-character current `git HEAD` and `"PASS"` verdicts from both `rev-fable` and
  `rev-astra`; and a local 0-CU `train_multiview.py --check-data-only` record whose sampler configuration
  (`train_multiview.data_check_config`: G, validation size, seed, probe pool, real-only, T25, K schedule) equals the
  launch's own (parsed from the remote arguments with the trainer's parser), on the same simulable mask and banned
  file, where every source with a positive sampling fraction has at least G = 16 molecules (and, for the probe, a
  pool of at least 16 molecules with 4 views).

### Real-pack data check (0 CU, CPU)

`real_pack_check.json` (`verify_real_packs.py --run`) records the three configurations loaded from the installed
packs. Each check is built from the launcher's own remote arguments (local paths substituted), so it uses exactly the
launch's sampler configuration: validation size 0 for the probe and 256 for both lite runs. Each check loads the
real packs with the launch's simulable mask (1,705,080 of 1,705,248 molecules simulable) and banned file (15,330
keys), materialises one training micro-batch, builds the validation groups and batches, and runs `evaluate_val` on
one validation batch with the warm-started model. Then the launcher gate runs on each record, and the dry-run plan is
recorded.

| Configuration | validation molecules | real 180 eV | real other | simulated | T25 | first batch (groups / spectra / candidates) | check time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| probe | 0 | 0 | 256 | 0 | 0 | 16 / 64 / 108 | 37 s |
| lite | 256 (16 batches) | 179,512 | 74,819 | 420,247 | 79,829 | 16 / 32 / 68 | 44 s |
| lite, real only | 256 (16 batches) | 179,512 | 74,819 | 0 | 0 | 16 / 38 / 76 | 35 s |

Peak RSS was 5.7 GB or less. Holding out 256 validation molecules reduces the real buckets slightly against the
round-2 record, which used no validation set. On the first validation batch, the warm-started v2 model scored a
same-formula MRR of 0.969 with pooled views (0.937 per single view). This is a code-path check, not a reading.

## Evaluation plan (not yet run; folds 0-4 only)

`eval_ma1a_orthogonality.py` first requires the evaluated checkpoint's own record AND its raw/EMA sibling to exist and
pass the health gate, and the run to be complete (`completed`, `global_step == total_steps`); otherwise it stops.

**Read lock.** Every read, including the judge and `boardsim_ac`, runs in-process inside `read_guard.ReadGuard`:
- It patches `pq.read_table` (the `pyarrow.parquet` facade and `pyarrow.parquet.core`), `pd.read_parquet` (paths and
  file handles), `pq.read_schema` and `pq.read_metadata` (footer only). It refuses `pq.ParquetFile`,
  `pq.ParquetDataset` and `pyarrow.dataset.dataset` on a protected path unless they run inside a guarded
  `read_table`. An `open` audit hook refuses the CASMI folders, the CASMI REACH cache and `sealed_1_3`.
- Strict phase (the evaluation's own reads): each read of the dev04 cube, the evaluation queries, the T07 scores or
  the `--scores` file must carry a pushed-down predicate: `fold in {0..4}` and `is_dev04 == True` for
  `molecules.parquet`, and `molecule_id in <development ids>` for every other table. The evaluation writes a
  development-only copy of the cube (molecules, candidates, every channel and baseline per-molecule table, with fresh
  SHA-256 values).
- Delegated phase (`judge.py cube --cube <copy>` and `boardsim_ac` with `BoardSimContext(cube_dir=<copy>)`, both
  in-process): every parquet under the installed inputs is protected. A read without a predicate gets one injected:
  `molecule_id in <development ids>` when the table has `molecule_id`, else `fold in {0..4}` (and `is_dev04`) when it
  has `fold` (the evaluation `population.parquet` read by a stage hook). A table with none of these columns (candidate
  key flags) holds no molecule rows and is read as is. The `boardsim_ac` manifest is read with `fold in {0..4,
  holdout}` (its 2,508 dev04 rows and 47 MetaSci holdout rows, which define the congener clusters of the `dev_2_3`
  split), and the read must return every row of the file.
- Every returned table's `fold` / `is_dev04` columns are checked, and a receipt lists every read with its predicate
  (given or injected). So the 32 external molecules never enter memory.

It reads, against W13-C1 v2 + T07, molecule by molecule:

- (a) standalone MRR@25 with a 10,000-draw paired bootstrap on Enveda natural products (all, and by regime: dual
  polarity, multi-adduct, multi-energy, single spectrum), TIMS Bench plant standards, Public natural products and
  GNPS timsTOF stress;
- (b) the mean within-molecule Spearman r against GLACIER v2, FLARE v2, FLARE v1 and ens4;
- (d1) a **local nested 5-fold OOF softmax linear spectral refit** (`stdR == 1.0`, every weight `>= 0`,
  NOT `combiner_v2`) of 5 channels against the same refit of the 4 shipped channels; priors are frozen and the
  held-out list is excluded through `identity.load_protected`;
- (d2) `judge.py cube --tier dev04` with the shipped W13-C1 blend (`w13c1_blend_hook.py`: `mol_top1_pubchem`,
  `w_base = 0.02`, `w_pub = 0.35`, `h1_frac = 0.25`, as in `w14_fast_bundle`), read full-stack against the frozen
  `wave_d_s4_t1a` baseline for MA-1A and for v2 + T07; the incremental MA-1A effect is the difference of those two
  readings. The hook recovers the spectral term with `cube_hooks.extract_shortlist_spectral_base`, which subtracts
  the prior and `a * formula_llr_fix3` exactly as the judge builds the total, so `stdR == 1.0` holds on the real
  spectral term (a test covers a non-zero formula term). (The round-1 hook imported
  `w14_t28_w13c1_3seed/eval_w13c1_3seed.py`, which cannot be imported on `main` because it needs the unmerged
  `ensemble_scorer`, and read a `formula_llr` column the cube does not have.)
- (d3) `boardsim_ac --split dev_2_3` with the same blend, on the development-only cube copy.

**CPU smoke runs (not MA-1A results).** These use the v2 + T07 scores in both arms, on the real cube under the
guard. The evaluation's own readings: 3,370 development molecules (folds 0-4 only, all `is_dev04`), 334,208 shortlist
rows aligned, every standalone difference exactly 0.0, and 4-channel refit mean weights ranker 0.17, GLACIER 0.35,
FLARE v1 0.22, FLARE v2 0.26. The delegated phase (both in-process,
inside the guard, on the development-only copy): 39 protected reads, 0 refused, peak RSS 6.05 GB. Injected
predicates covered the evaluation `population.parquet` tables, the `evaluation_runs` hide and spectra tables, the
REACH score cache and pools, and the W13-C1 v2 score table; the two `eval_boardsim_ac` key and parent-SMILES tables
have no molecule columns. The judge gave the same reading as the round-2 subprocess run (`KEEP` for v2 + T07
full-stack vs `wave_d_s4_t1a`; noref Enveda natural products `+0.0267`, n = 168; TIMS Bench plant standards
`+0.0000`, n = 17; dev 0-4 `+0.0094`). `boardsim_ac dev_2_3` (shipped blend vs W13-C1 off) ran in 264 s:
overall `+0.0023 [+0.0006, +0.0050]` over 470 clusters, `max_abs_std_ratio_err` `4.4e-16`. These are the known shipped
stack, not readings of MA-1A.

## Health policy for warm-started groups (coordinator #120/#129)

The health gate asks each module meant to adapt to move at least 1% (relative L2), and it is never waived. If the
probe shows a warm-started group moving too little, the coordinator adjusts its learning rate or freezes it. Either
change is a new commit with a new review and pass record: the launcher does not expose learning rates, and a frozen
group would still be listed in the model's expected modules, so `model_health` would also need that change.

## Disclosure

During round 1, while looking for the warm-start checkpoint, I ran `find / -name "w13c1_subformula_v2_last*"`. That
traversal could list entries inside the locked CASMI folders. I stopped it within seconds. It matched file names only
and read no file contents; its output showed only names that match the checkpoint pattern. Separately,
`ls ../mass-spec/build` printed the folder name `casmi_reach_v2_cache`; I did not open or list that folder. The
reviewer (Fable, #121) accepted this as disclosed: no evaluation information could reach a decision and no rerun is
needed.

## Next step

The pre-GPU reviewers (Fable and Astra) audit `git diff main...HEAD`. After both PASS, the coordinator writes the
pass record (full HEAD SHA) and runs the 25-step probe (cap 1.5 CU, allocation to stop); the lite run follows only
if the probe completes and its movement is acceptable. If the probe's startup deadline is reached (exit 7), stop and
report.
