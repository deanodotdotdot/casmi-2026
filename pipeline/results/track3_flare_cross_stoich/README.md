# FLARE-Cross-Stoich (Deep Research Idea #18, Track 3)

## Verdict: not kept (`DROP`), 3 December 2026

The trained head is healthy, and on its own it ranks better than FLARE v2. In the shipped stack it adds nothing, and
it costs Enveda natural products and TIMS Bench plant standards. Every judged read fails the Track 3 gate. The
experiment is not kept. No CASMI file was read.

**The judged reads** (`judge.py cube --tier dev04` against the frozen `wave_d_s4_t1a`; paired difference of MRR@25 in
`noref`, the judge's verdict mode, with its 95% interval; records in [`judge/`](judge/)):

| Read | `np_cho` (717) | `np_chno` (277) | `np_0_4` (1,029) | `enveda_0_4` (168) | `timsbench` (17) | `dev_pubchem_only` (501) | Judge |
|---|---|---|---|---|---|---|---|
| Primary, declared before the read: the head's score in FLARE v2's slot | -0.0041 [-0.0090, +0.0004] | -0.0036 [-0.0110, +0.0034] | -0.0040 [-0.0079, -0.0004] | -0.0139 [-0.0283, -0.0028] | -0.0392 [-0.1078, 0] | +0.0040 [-0.0010, +0.0092] | `DROP` |
| The same, stereo stripped from the head's input | -0.0042 [-0.0091, +0.0003] | -0.0037 [-0.0111, +0.0034] | -0.0041 [-0.0080, -0.0005] | -0.0139 [-0.0283, -0.0028] | -0.0392 [-0.1078, 0] | +0.0017 [-0.0030, +0.0064] | `DROP` |
| The reviewed plan: the head's correction as an added channel, weight chosen out of fold | -0.0002 [-0.0009, +0.0002] | -0.0020 [-0.0060, 0] | -0.0007 [-0.0019, +0.0001] | -0.0030 [-0.0089, 0] | -0.0098 [-0.0294, 0] | -0.0010 [-0.0035, +0.0007] | `INCONCLUSIVE` |
| Added after the primary read: the head's score matched to FLARE v2's spread in each molecule | +0.0003 [-0.0024, +0.0031] | -0.0016 [-0.0054, +0.0006] | -0.0004 [-0.0025, +0.0016] | -0.0048 [-0.0122, -0.0005] | -0.0098 [-0.0294, 0] | +0.0021 [-0.0018, +0.0062] | `INCONCLUSIVE` |

- **The gate** asks for `np_cho` at least `+0.020` with its interval above zero, `np_chno` at least `-0.005`, and no
  fall on `enveda_0_4` or `timsbench`. No read comes near the `np_cho` bar, and every read falls on Enveda natural
  products and on TIMS Bench plant standards (one or two of the 17 standards lose a place).
- **The primary read in the other modes:** `np_cho` `-0.0028` (`twins`) and `-0.0041` (`nolib`); `enveda_0_4`
  `-0.0028` (`twins`) and `-0.0159` (`nolib`).
- **The out-of-fold weight** of the added channel is `0.1` times FLARE v2's weight in folds 0, 1 and 2, and `0` in
  folds 3 and 4 ([`phase2_oof.json`](phase2_oof.json)). The stack's own data gives the head almost no weight. The
  primary drop-in equals a weight of `1`.
- **The stereo conditions** of the decision rule fail too. Among the 662 `np_cho` molecules whose best wrong
  candidate (in the baseline's own ranking) carries no stereo marks, the primary read's difference is `-0.0046`
  [`-0.0099`, `+0.0003`]. It is not positive. Among the 55 whose best wrong candidate carries stereo marks it is
  `+0.0021` [`0`, `+0.0057`].

**Why it fails** (the reads behind this are in [`phase2_cube.json`](phase2_cube.json) and
[`phase2_posthoc_vm.json`](phase2_posthoc_vm.json)):

- **On its own, the head is better than FLARE v2.** Each channel alone, MRR@25 over the shortlist, development folds
  only: `np_cho` `0.3371` against FLARE v2's `0.3143` (`+0.0228` [`+0.0100`, `+0.0359`]); `enveda_0_4` `0.3986`
  against `0.3463` (`+0.0524` [`+0.0267`, `+0.0807`]); `np_chno` `+0.0354`; `np_0_4` `+0.0262`; `timsbench`
  `+0.0247` [`-0.041`, `+0.118`]; `dev_pubchem_only` `+0.0026`. The stop line (`np_cho` at most `0.3178`) is not hit.
- **The stack already holds what it adds.** The stack reads `0.632` on `np_cho`, against `0.337` for the head alone.
  Inside each molecule, the head's correction correlates `0.76` with FLARE v2's own score and `0.43` with GLACIER v2
  (FLARE v2 with GLACIER v2: `0.47`). The correction mostly repeats FLARE v2's order.
- **The drop-in widened FLARE's spread.** Inside each molecule the head's score spreads 1.58 times as wide as FLARE
  v2's (`0.0618` against `0.0391`). The drop-in kept FLARE v2's scale in `combiner_v2`, so it gave the FLARE slot
  about 1.58 times its weight. That costs Enveda natural products and TIMS Bench plant standards. When the spread is
  matched, or the weight is chosen out of fold, the change is about zero.
- **A part of the head's gain is a stereo prior.** Answers carry stereo marks in 0% (Enveda natural products, TIMS
  Bench plant standards), 1.5% (Public natural products) and 0.5% (GNPS timsTOF stress) of cases, against 22% to 45%
  of the other candidates. Alone, the head with stereo stripped from its input keeps about 70% of its gain over FLARE
  v2 (`np_cho` `+0.0162` of `+0.0228`; Enveda `+0.0369` of `+0.0524`). So about 30% of the standalone gain comes from
  reading stereo marks. In the stack the two scorings read the same within `0.0001` on the four gate slices.

**Health on the saved tensors passes** ([`phase2_health.json`](phase2_health.json), made by
[`phase2_health.py`](phase2_health.py)):

- Every head group moved: relative L2 from `0.265` (atom input) to `0.652` (bond input), `0.397` for the whole head.
  The zero-initialised stoichiometry tokens (RMS `0.041`) and structure classes (`0.032`) moved. The smallest tensor
  moved `3.1%`.
- Every conditioning table, unknown row and unknown column moved and has a norm above zero (unknown adduct row:
  relative movement `1.06`, norm `0.41`).
- `w` (`delta_gate`) is `0.00767` at the best checkpoint, above 0. No learnable scalar has a clamp.
- The frozen backbones did not change during training: FLARE v2's digest is the same on the VM before and after and
  here; GLACIER v2's is the same on the VM before and after.
- **One difference, explained:** GLACIER v2's digest on this box (`6f9d01eb...`) is not the VM's (`d4439ea7...`). Its
  loader folds a conditioning vector into the atom encoder's bias (a matrix product), and the last bit of that product
  depends on the machine's BLAS. The checkpoint files match their SHA-256. The local CPU scores match the VM's within
  `1.3e-5` on 25 molecules (2,469 rows), with the same first candidate in 25 of 25
  ([`phase2_cpu_rescore_parity.json`](phase2_cpu_rescore_parity.json)).
- The best checkpoint is step 16,000 of 22,939, at the panel's maximum (`0.7169`; it rose from `0.6905` at step 0).
  On the panel's 393 CHO molecules the final score's MRR is `0.6647` against the anchor's `0.6293`.
- The five segments resumed at 4,857, 9,677, 14,547 and 19,411, each where the one before ended; the last finished.
  The bfloat16 gap of each segment's first batch is within its bound. The anchor parity against the cube passed on
  all 337,406 rows (largest gap `1.8e-5`).
- **A finding from the panel ablation:** without the stoichiometry tokens the cross-attention score's own MRR falls
  (`-0.0048` on CHO), but the final score's MRR rises slightly (`+0.0017` on CHO, `+0.0028` on all). By the final
  score, the stoichiometry tokens carry no measurable gain on the panel.

**Compute.** Two numbers, which measure different things:

- **The run's own cost, by time:** the L4 session was held from 18:53:56 to 00:10:58 UTC (5.28 hours). At 2.73
  compute units an hour that is about 14.4 units. The launcher planned with 2.33 units an hour, so its worst case of
  14.0 units was about 0.4 units short.
- **The fall of the account balance during the run:** 20.61 units. It includes five other sessions.
- Phase 2 used no GPU (0 units).

**What was read, and in what order.** The decision rule was written before any score of the trained head was read.
The mechanics of the primary read were committed before the cube was read (`ea444a1b`). The variance-matched read was
added after the primary read, and the out-of-fold read after I found that the mechanics had dropped the reviewed
plan's added channel; each was committed before it was run (`bae66a17`, `06577fee`). The sections "How the judged
read is made" and the two after it give the details.

**Files outside git.** `main` reads none of them. The training pack is installed read-only in the main checkout as
the input of the open queue items #28 and #14a. The checkpoints and score tables may be deleted with the worktree: no
open queue item names them. Both lists are in section "Files outside git".

Branch `exp-w5-flare-cross-stoich`. The first pre-run review returned `BLOCKED` on `e99fd7b3`; the second returned
`PASS` on `69e24101`. The coordinator ran the Colab session `fcs-w5` from 18:30 UTC on 2 December to 00:11 UTC on 3
December 2026.

**Where this model may be read.** Only on the dev04 cube's molecules (3,390 molecules of the four development
datasets; their answers are banned from the training pack by `metric_key` and by `plain_ik14`) and on the external
checks. Never read it on a whole development dataset: it was trained on 8,357 development answers outside the cube
(Public natural products and GNPS timsTOF stress, folds 0 to 4), as the shipped models were. The same statement is in
the leakage audit, in every checkpoint's metadata and in every checkpoint's `.record.json` (`evaluation_scope`).

## Hypothesis

FLARE v2 scores a candidate by matching each peak to its best atom and each atom to its best peak (MaxSim). It does
not know which subformula a peak explains, and it does not see bonds. A small cross-attention head that reads, on
every peak, the exact-mass subformula and neutral loss under the candidate's formula, and, on the molecule side,
explicit bond tokens (glycosidic, ester, lactone, ring junction and others), should separate same-formula isomers
that FLARE v2 confuses. Both backbones stay frozen. The head adds a learned, zero-initialised correction to FLARE
v2's own score.

The gate (from the coordinator's brief): on dev04 as an added channel to `wave_d_s4_t1a`, np_cho at least `+0.020`
with its 95% interval above zero, np_chno at least `-0.005`, no fall on enveda_0_4 or timsbench, the judge's
`KEEP`, and all six model-health gates. Stop early if the standalone np_cho MRR@25 is at most `0.3178` (FLARE v2's).

The earlier attempt ([`track3_flare_cross`](../track3_flare_cross/), graveyard `flare-cross-v2-02dec`) unfroze both
backbones, drew only about 82,000 training samples, never had FLARE v2 as an exact anchor, and left the
unknown-adduct row at norm 0. It fell below FLARE v2 on every slice. This design differs on each of those points.

## Fixes after the pre-run review (2 December 2026)

The reviewer's pre-run audit of commit `e99fd7b3` returned `BLOCKED`. Every blocker and warning was fixed, and the
packs and the audit were built again. The table says what was wrong, what changed, and which test guards it.

| Item | What was wrong | What changed | Test |
|---|---|---|---|
| B1 | `Series.map(formula_to_key)` gave a float64 column when one formula did not parse. A float64 loses the low bits of a key above 2^53, which hold the Cl, Br and I counts. The reviewer counted 82,422 molecules with a wrong key. | `formula_keys` builds the keys straight into a uint64 array and drops the formulas that do not parse first. The build fails unless every key decodes to its formula, every pool member has its pool's key, and every molecule's own structure has the molecule's key. Real molecules take the formula of their own SMILES (the formula their pool is keyed by; it differed from the data's formula for 0 molecules). A decoy whose SMILES formula differs from its pool's key is dropped (0 were). The written parquet columns are read back and checked. | `test_formula_keys_stay_exact_above_2_53`, `test_pack_formula_consistency_check`, `test_built_pack_bans_every_cube_answer_by_both_keys_and_keeps_dev_answers_off_the_panel` |
| B2 | Development answers outside the cube were in the pack (allowed), but some were validation molecules and validation-panel rows, the `plain_ik14` keys of more than 200 cube answers were not banned, and the audit did not count them. | Every answer of the cube's molecules and every unseen development answer is banned by its `metric_key` and by its `plain_ik14`. A key block that holds any development answer, of any fold, is never a validation block, and no development answer is a panel decoy (115 such decoys left the panel). The audit counts the development answers that are trained on (`dev_answers_outside_cube_trained_on`), and [`dev_answers_trained_on.tsv`](dev_answers_trained_on.tsv) lists them. The read scope above is in the audit, in every checkpoint's metadata and in every `.record.json`. | the same built-pack test |
| B3 | The launcher passed `--resume` to every segment, and the trainer started from step 0 when `train_state.pt` was missing. | The trainer refuses `--resume` unless both `train_state.pt` and `head_init.pt` exist, and refuses a fresh start in a directory that holds either. The launcher's first segment does not pass `--resume`; later segments do. `--resume-local` fails at the plan when either file is missing. | `test_cpu_smoke_train_and_score`, `test_colab_plan_budget_and_commands`, `test_colab_train_mocked_session_downloads_and_releases` |
| W1 | The zero-initialised groups passed when they moved at all. | `table_movement` checks each conditioning table and each unknown entry (adduct row, instrument row, energy column) against a threshold. A table that starts at random values must move by at least 1% of its own norm. A zero-initialised table must end with an RMS per element of at least 1% of the RMS of a standard initialisation of the same layer (PyTorch's Linear initialisation; std 0.02 for embeddings). At the end of training the trainer runs the validation panel three times (full head, without the stoichiometry tokens, without the atom and bond classes) and writes the result into both records (`panel_ablation`). `--panel-ablation CKPT` does the same for a saved checkpoint. | `test_table_movement_thresholds_are_real`, `test_ablation_switches_remove_their_inputs`, `test_cpu_smoke_train_and_score` |
| W2 | A final `w <= 0` did not fail the run. | It is a health failure (`gate_w`). | `test_health_record_fails_when_the_gate_is_not_positive` |
| W3 | The head may learn a stereo shortcut. | Training is unchanged. `--head-strip-stereo` scores with the head reading stereo-free molecules: the frozen towers encode the stereo-free graph for the head, with its atoms aligned to the stereo graph, while the anchor keeps the stereo graph. It writes `dev04_fcs_scores_head_nostereo.parquet`. The launcher runs it after the main scoring when the deadline allows. | `test_head_nostereo_graph_is_aligned_with_the_stereo_graph`, `test_cpu_smoke_train_and_score` |
| W4 | The record did not say plainly which simulated set is used. | The section "Training data" says it. Phase 2 reports the correlation of the head's correction with the GLACIER v2 channel. | (record) |
| W5 | The 15 CU cap depended on an outside `timeout`, and the stated worst case left out the poll grace, retries and transfers. | The launcher holds its own deadline and a watchdog, turns SIGTERM into the same clean stop as SIGINT, drops queued upload parts on an interrupt, downloads in the main thread, and stops after segment 1 when less than 60% of one epoch can be reached (section "The GPU run"). | `test_launcher_shortens_segments_to_the_deadline_and_keeps_the_scoring`, `test_launcher_stops_when_under_60pct_of_an_epoch_is_projected`, `test_deadline_watchdog_fires_once_and_disarms`, `test_upload_drops_queued_parts_on_interrupt`, `test_launcher_turns_sigterm_into_a_clean_stop` |
| W6 | The VM installed whatever RDKit pip chose. | The set-up installs `rdkit==2026.3.3` (the local version) when the VM has another version, and fails if the version is still different. After the release, the launcher compares `fcs_anchor` with the cube's `flare_v2_score_fe` on every row and writes `anchor_parity.json` (tolerance 1e-4). | `test_anchor_parity_against_the_cube`, `test_colab_plan_budget_and_commands` |
| W7 | The module was `flare_cross.py`. | It is `pipeline/isomer_rank/flare_cross_stoich.py`. | all |
| W8 | Validation molecules could share a key block with training molecules through their `inchikey14` alias. | The validation keys are both keys of each validation molecule. A training molecule, simulated structure or pool member that carries one of them under either key leaves the pack. The build checks that training and validation share no key of either kind. | the built pack's assertions (`train_val_overlap_prefix14_or_inchikey14`: 0) |
| W10 | Training passed energy-bin centres to the stoichiometry tokens' `ce_norm`; scoring passed the raw energies. | `spectrum_item` computes `ce_norm` from the bin centres in both. On a GPU, the first batch of every segment also computes the anchor in float32 (TF32 off) and fails the segment when the bfloat16 anchor differs by more than 0.01 on any pair or by more than 0.002 on average (section "Measured on the CPU"). | `test_stoich_tokens_same_for_raw_energies_and_bin_centres`, `test_anchor_gap_check_passes_and_fails_at_the_bound` |

**What B1 changed in the pack.** Molecules that can be trained on (they have at least one same-formula decoy) rose
from 819,938 to 892,823 (+72,885): simulated from 730,097 to 795,201 (+65,104), real from 89,841 to 97,622 (+7,781).
These are net changes of the whole rebuild. B2 and W8 moved a few hundred molecules the other way. 129,608 of the
trainable molecules hold Cl, Br or I (117,413 simulated, 12,195 real). Isomer pools rose from 131,885 to 162,059 and
structures from 2,680,119 to 3,128,890.

## What was built

| File | What it is |
|---|---|
| [`pipeline/isomer_rank/flare_cross_stoich.py`](../../isomer_rank/flare_cross_stoich.py) | The model (`flare_cross_stoich_v1`): frozen FLARE v2 and GLACIER v2, the cross-attention head, structure tokens, checkpoint save and load with SHA-256 checks of both backbones, the stereo-free head input, the ablation switches and the health helpers (`table_movement`). |
| [`pipeline/isomer_rank/subformula.py`](../../isomer_rank/subformula.py) | The exact-mass subformula solver, brought over from `exp-w3-subformula-stoich` (`pipeline/spectra/subformula.py` there), plus `peak_stoich_features`, which keeps the peaks in the order FLARE's DreaMS rows have. |
| [`prepare_pack.py`](prepare_pack.py) | Builds the training pack and the dev04 evaluation pack in this worktree's `build/`, and writes the leakage audit and the list of development answers trained on. |
| [`train_flare_cross_stoich.py`](train_flare_cross_stoich.py) | The trainer (segments that resume from `train_state.pt`), the dev04 scorer (`--head-strip-stereo` for the stereo-free head input) and the panel ablation (`--panel-ablation`). |
| [`colab_train_flare_cross_stoich.py`](colab_train_flare_cross_stoich.py) | The Colab launcher on `pipeline/colab_client.py` (`plan`: 0 CU; `train`: the coordinator only). |
| [`cpu_bench.py`](cpu_bench.py) | CPU measurements on the real pack and a three-step CPU run of the real training loop; writes [`cpu_bench.json`](cpu_bench.json). |
| [`bf16_anchor_gap.py`](bf16_anchor_gap.py) | The gap between the bfloat16 and the float32 anchor on real training batches (CPU); writes [`bf16_anchor_gap.json`](bf16_anchor_gap.json). |
| [`leakage_audit.json`](leakage_audit.json) | The pack builder's audit (a copy of `build/track3_flare_cross_stoich/train_pack/leakage_audit.json`). |
| [`dev_answers_trained_on.tsv`](dev_answers_trained_on.tsv) | The development answers outside the cube that are in the training pack: 14-character key, datasets, molecules, spectra and pool structures (a copy of the pack's file). |
| [`pipeline/tests/test_flare_cross_stoich.py`](../../tests/test_flare_cross_stoich.py), [`pipeline/tests/test_subformula_peak_stoich.py`](../../tests/test_subformula_peak_stoich.py) | The tests. |

## Design

- **Score.** `score = anchor + w * (c - mean over the same (spectrum, candidate formula) group of c)`.
  - `anchor` is FLARE v2's MaxSim score, recomputed with the production scorer's arithmetic. This includes its
    float16 storage of atom tokens.
  - `c` is the head's score.
  - `w` (`delta_gate`) is a scalar that starts at exactly 0, so at initialisation the score equals the anchor
    exactly. The anchor itself equals FLARE v2's shipped dev04 channel within 1e-5, the float noise of a different
    batching. A final `w <= 0` fails the health audit.
  - The training loss compares candidates of one formula only, so it cannot fix the head's offset between
    formulas. Centring the head's score within each (spectrum, formula) group removes that offset in training and in
    scoring alike.
- **Losses.** The main loss is a cross-entropy over the answer and up to 15 same-formula decoys on the final score.
  It uses FLARE v2's trained logit scale (`99.99443`) as a fixed constant, not a learnable parameter. An auxiliary
  cross-entropy on `c` alone (weight 0.5) gives the head a gradient from the first step, while `w` is still 0.
- **The head.** It has 1,747,971 trained parameters (d 192, 2 bidirectional layers, 4 heads).
  - Peak side: FLARE's peak states (1024-d, before `peak_proj`), each peak's best MaxSim similarity, 20 continuous
    subformula features, and three categorical tokens: neutral loss (33 classes), fragment O count, fragment DBE.
    The collision energy in the subformula features is the centre of the spectrum's energy bins, in training and in
    scoring alike.
  - Molecule side: FLARE's and GLACIER v2's atom states (256-d each), each atom's best MaxSim similarity, seven atom
    classes, and one token per bond. A bond token holds its bond type, three properties and eight bond classes:
    glycosidic, ester, lactone, amide, allylic, benzylic, ring junction, ether.
  - Context: adduct, instrument and collision-energy tables, each with an unknown entry.
  - Every new stoichiometry and structure table starts at zero.
- **Unknown dropout.** The head's adduct, instrument and energy are each set to unknown with probability 0.15. This
  trains the unknown entries. The anchor always reads the true values.
- **Attention masks.** The head's own attention masks keys (`key`). The frozen FLARE v2 DreaMS keeps the
  `legacy_query` masking it was trained with. Switching it would change FLARE v2's outputs and break the parity with
  the shipped channel. `pipeline/flare/_dreams.py` already offers `key` behind a flag, so no shared code was changed.
  Both modes are written into the checkpoint's metadata.
- **Stereo.** `strip_stereo=False` in training and in the main scoring. The model refuses a checkpoint or
  featurization that strips stereo. The scoring option `--head-strip-stereo` gives the head a stereo-free copy of each
  candidate and leaves the anchor on the stereo graph (W3).
- **Ablation switches.** `ablated(head, "stoich")` removes the stoichiometry tokens from the peak side, and
  `ablated(head, "structure_classes")` removes the atom and bond classes from the molecule side. They are used only to
  read the validation panel.
- **No cache of backbone outputs.** The frozen encoders run live under `no_grad` (bfloat16 autocast in training,
  float32 with TF32 off in scoring). The reasons:
  - Caching the peak and atom states of every spectrum and of every decoy would take about 40 GB.
  - On the CPU the frozen forward passes are a third of a step or less.
  - One code path keeps the zero-init parity exact.

## Training data (this worktree's `build/track3_flare_cross_stoich/`)

**The simulated half is GLACIER v1, not the set FLARE v2 was trained on (W4).** The pack's simulated spectra are the
on-box GLACIER v1 simulations (`glacier_msg.ckpt`, `/home/dean/mass-spec/build/glacier/simulations/MH_{20,35,60}eV`):
`[M+H]+` only, a QTOF instrument, at 20, 35 and 60 eV, with no negative mode. FLARE v2 was trained on the simulation
factory's set instead: positive `[M+H]+`, negative `[M-H]-` and formate adducts, at 50, 35 and 15 eV. The factory's
parquets are no longer on this box. Both sets come from the same 831,511-structure population. So the head learns its
simulated half from another simulator, instrument, polarity mix and energy grid than its anchor learned from. Phase 2
reports how the head's correction correlates with the GLACIER v2 channel of the cube. To use the factory set, it must
be generated again (the sim-factory README) and the pack rebuilt with `--sim-source factory --sim-factory-dir <dir>`.

| | Real | Simulated | Total |
|---|---:|---:|---:|
| Molecules (training split) | 98,288 | 805,342 | 903,630 |
| CHO molecules | 13,082 | 246,629 | 259,711 (28.7%) |
| Spectra | 442,455 | 2,416,026 | 2,858,481 |
| CHO spectra | 49,927 | 739,887 | 789,814 (27.6%) |

- Real spectra: 12,809 on timsTOF; 127,249 negative-mode spectra. At most 6 spectra per molecule.
- Real molecules: 434 charged molecules were dropped, and 94 had a formula without a key (a label, a charge or an
  element outside the key). On the simulated side, 15,846 charged and 154 unsimulable structures were dropped.
- Peaks: 238,158,287 in total, the top 100 per spectrum.
- Structures: 3,128,890 (answers and decoys). Same-formula decoy pools: 162,059, up to 24 isomers each.
- Formula checks: all 904,479 molecules and 5,638,586 pool memberships have exact uint64 keys that decode to their
  formulas. 742 molecules have no pool.
- Molecules with at least one decoy, so that they can be trained on: 892,823 (795,201 simulated, 97,622 real;
  259,046 CHO).
- One epoch draws 1,101,110 samples (real molecules 3 times, real CHO molecules 4 times, simulated molecules once):
  22,939 steps of 48.
- Validation panel: 829 rows on 849 held-out molecules, chosen by key block. 393 CHO, 285 CHNO, 151 other, 210
  negative-mode. **It has no real timsTOF row any more.** Nearly every real timsTOF molecule is a development answer
  (Enveda natural products or GNPS timsTOF stress), and B2 keeps development answers off the panel. The panel's
  `real_timstof` slice is empty (its MRR is `NaN`). The best checkpoint is still chosen by
  `0.5 * (MRR all + MRR CHO)`.
- **Development answers outside the cube that are trained on:** 8,357 molecules (8,325 real, 32 simulated) in 8,370
  key blocks, with 37,033 spectra and 5,990 pool structures. By dataset: 5,719 key blocks of GNPS timsTOF stress
  only, 2,628 of Public natural products only, 23 of both. None is on the validation panel.
- dev04 evaluation pack: the four development datasets (Enveda natural products, TIMS Bench plant standards, Public
  natural products, GNPS timsTOF stress). 3,390 molecules, 337,406 shortlist rows, 266,783 unique SMILES and 7,045
  spectra. The pack holds no label column.

## Leakage audit ([`leakage_audit.json`](leakage_audit.json))

- **Banned keys: 7,452.** They come from these lists, which overlap:

  | Source | Keys |
  |---|---:|
  | `exclude_keys` | 5,806 |
  | Alias keys | 683 |
  | `final_slice_t1.txt` | 579 (491 lines) |
  | Identity registry (CASMI members included) | 1,460 |
  | Development answers, by `metric_key` and `plain_ik14`: every unseen answer and every answer of the cube's molecules | 3,418 |

  The cube's 3,390 molecules have 3,153 answer `metric_key`s and 3,165 answer `plain_ik14`s. 252 of the
  `plain_ik14`s are not among the `metric_key`s: these are the keys the first build missed. All are banned now, and
  the build fails if any cube answer key is not banned.
- Every required held-out key was found in the banned set: 0 missing.
- **Leakage hits: 0** in every check:

  | Checked | Hits |
  |---|---:|
  | Banned keys among molecules (full key, 14-character key, `inchikey14`) | 0 |
  | Banned keys among spectra | 0 |
  | Banned keys among structures | 0 |
  | Banned keys among validation rows | 0 |
  | Banned development-answer blocks among molecules | 0 |
  | Banned development-answer blocks among structures | 0 |
  | Training and validation sharing a 14-character key or an `inchikey14` | 0 |
  | Validation structures in the training pools | 0 |
  | Development answers on the validation panel | 0 |

- **CASMI files read: 0.** CASMI keys are banned through the identity registry's dataset membership, without
  opening a CASMI spectrum or answer file.
- Rows dropped from the source: 203,386 of 2,235,970 combined real rows were banned. On the simulated side, 337
  structures were banned and 248 shared a key block with a real or validation molecule.

## Measured on the CPU ([`cpu_bench.json`](cpu_bench.json), [`bf16_anchor_gap.json`](bf16_anchor_gap.json))

These numbers were measured on 4 CPU threads, `nice -n 10`, with the rebuilt pack and the real checkpoints.

- **Parameters:**

  | Part | Parameters |
  |---|---:|
  | Trained: the head | 1,747,971 |
  | Frozen: FLARE v2 | 99,948,371 |
  | Frozen: GLACIER v2 Graphormer | 3,983,240 |
  | Frozen: GLACIER v2's unused projections, set to zero | 65,536 |
  | Frozen in total | 103,997,147 |

- **Loading the pack:** 5.9 s.
- **Building one batch of 48 in one process:** 1.25 to 1.98 s (mean 1.51 s). This covers graph featurization,
  structure tokens, subformula tokens and collation, for about 740 (spectrum, candidate) pairs.
  - 10 DataLoader workers on the L4 VM can build about 6 batches a second, more than the GPU is expected to use.
  - 88.2% of peaks have a subformula under the answer's formula.
- **FLARE v2 on training batches** (288 spectra, the answer against up to 15 same-formula decoys):
  - it ranks the answer first in 67.4% of rows;
  - the answer's mean softmax probability at FLARE v2's logit scale is 0.60.

  So the anchor is not saturated, and the main loss has signal. Even so, FLARE v2 was trained on many of the same
  molecules, so it is stronger on them than on unseen molecules.
- **FLARE v2 on the first 300 rows of the validation panel** (up to 32 candidates per row):

  | Slice | Rows | MRR | Top-1 |
  |---|---:|---:|---:|
  | All | 300 | 0.746 | 0.630 |
  | CHO | 152 | 0.620 | 0.461 |
  | CHNO | 100 | 0.908 | 0.840 |
  | Negative mode | 67 | 0.745 | 0.627 |
  | Real timsTOF | 0 | | |

  The head at zero initialisation gives the same numbers exactly. FLARE v2 may have seen the panel's molecules in its
  own training, so the panel's anchor is optimistic. The panel chooses the best checkpoint. dev04 is the real test.
- **bfloat16 against float32 anchor** (`bf16_anchor_gap.py`; CPU bfloat16 autocast, 8 real training batches, 128
  spectra, 1,969 pairs): largest gap 0.0024, mean gap 0.00033, the same top candidate in every spectrum. The median
  gap between the top two candidates is 0.003 to 0.038 per batch. The trainer's bounds, 0.01 on any pair and 0.002
  on average, are about 4 and 6 times the measured values. CUDA autocast casts a slightly different set of operations,
  so the GPU run checks its own first batch against the same bounds.
- **Three CPU steps of the real training loop** (batch 8, 8 candidates, 2 forked DataLoader workers):
  - the loop runs, and both frozen backbones keep their digests (relative movement exactly 0.0);
  - the head moved by a relative L2 of 0.024;
  - every conditioning table had a gradient at the first step, the unknown-adduct row (0.0079), the
    unknown-instrument row (0.0026) and the unknown-energy column (0.0040) included;
  - `delta_gate` had a gradient at the first step (0.84) and moved to -0.0013.

  Three steps are far too few to pass the health audit, and the audit fails them, as it should: `context_tables`
  moved 0.0095 (< 0.01), `energy_in` 0.0065 (< 0.01), `atom_class_in` and `bond_class_in` reached an RMS of 0.0015
  and 0.0016 (< 0.0022 and 0.0020), and `w = -0.0013` fails `gate_w`. The panel ablation ran on the 40-row panel of
  that run. The gates are read on the Colab run.

## Tests

`pipeline/tests/test_flare_cross_stoich.py` holds 31 tests: 30 run on tiny random checkpoints or the built pack, and
1 slow test runs on the real checkpoints. `pipeline/tests/test_subformula_peak_stoich.py` holds 7.

The five tests the brief requires:

1. **Zero-init parity.**
   - `test_zero_init_score_equals_frozen_anchor`: the score equals the anchor exactly (`torch.equal`). The anchor
     equals `score_candidates` within 2e-6. Unknown dropout on the head leaves the anchor unchanged.
   - `test_real_checkpoints_anchor_matches_cube_flare_v2_and_zero_init_parity` (slow): real FLARE v2 and GLACIER
     v2, 300 shortlist rows of 3 dev04 molecules.
     - The score equals the anchor exactly.
     - The anchor equals the production scorer (`pipeline.flare.scorer.score_shortlist`, formate_equal, CPU)
       within 1e-5.
     - The anchor equals the cube's `flare_v2_score_fe` within 1e-5, with the same top candidate for each molecule.
2. **Gradient flow** (`test_gradient_reaches_every_new_table_and_no_frozen_parameter`).
   - A gradient reaches every new conditioning table, the unknown-adduct row, the unknown-instrument row and
     `delta_gate`.
   - No frozen parameter requires or receives a gradient.
   - The backbones stay in eval mode.
3. **Movement in `.record.json`** (`test_cpu_smoke_train_and_score`, `test_table_movement_thresholds_are_real`).
   - Frozen modules have a relative L2 of exactly 0.0, with equal digests before and after.
   - The head moves at least 0.01, and each table and unknown entry is checked against its own threshold. A
     zero-initialised table that moves by 1e-6 fails.
   - The record's movement equals the movement computed again from the saved `.pt` tensors.
4. **Clamp headroom and sign** (`test_learnable_scalars_and_clamp_headroom`,
   `test_health_record_fails_when_the_gate_is_not_positive`). The only learnable scalar is `delta_gate`, which is
   unbounded and must end above 0. The audit lists FLARE v2's frozen scalars, and the main loss reads a constant logit
   scale.
5. **CPU smoke run.**
   - `test_cpu_smoke_train_and_score`: two segments with a resume, then dev04 scoring with production pooling, with
     and without the stereo-free head input. The anchor equals the production FLARE scorer within 2e-6. The scorer
     refuses a CASMI dataset. A `--resume` without saved state, and a fresh start over saved state, are refused.
   - `test_colab_bundle_layout_runs_trainer_and_scorer`: the same, run as on the VM from the uploaded code bundle,
     with forked DataLoader workers.

The tests added for the review:
- formula keys above 2^53 with Cl, Br and I, and the pack's formula consistency check;
- the built pack: every cube answer banned by both keys, no development answer on the panel or among the validation
  molecules, uint64 key columns that decode to their formulas (this test skips when the pack is not built);
- the same stoichiometry tokens for raw energies and for bin centres;
- the bfloat16 gap check at its bounds;
- the closing panel ablation runs only when it fits before the segment's `timeout`;
- real table-movement thresholds, the sign of `w`, the ablation switches, and the stereo-free head graph's alignment;
- the launcher: segments shortened to the deadline with the scoring kept, the stop under 60% of an epoch, the
  watchdog, queued upload parts dropped on an interrupt, SIGTERM turned into a clean stop (in a child process), and
  the anchor parity against the cube.

Other tests cover:
- structure tokens (glycosidic, ester, lactone, ring junction);
- the production featurization, with stereo kept;
- group centring;
- invariance to atom and bond order;
- the energy bits round trip;
- the Colab plan (budget, L4 only, every remote `timeout` at most 3,300 s, a refused budget over 15 CU or too small
  for one segment and the scoring);
- a mocked Colab run: downloads after each segment, scoring, and release of the VM;
- a failed Colab segment: its outputs are kept, and the VM is released;
- forked DataLoader workers after a parent forward pass. This test hangs with the old initializer.

Suite runs on 2 December 2026 (after the fixes; the built-pack test ran on the rebuilt pack):
- `pytest pipeline/tests/test_repo_invariants.py`: 7 passed.
- `pytest pipeline/tests/test_flare_cross_stoich.py pipeline/tests/test_subformula_peak_stoich.py`: 38 passed, 0 skipped (26 s).
- `scripts/run_tests.sh full`: 1,075 passed, 11 skipped (7 min 50 s). The suite skipped 11 tests before the fixes too;
  none of them is in this experiment's two test files, which ran with 0 skips above.

## The GPU run (for the coordinator, after the reviewer's pre-run `PASS`)

The launcher is [`colab_train_flare_cross_stoich.py`](colab_train_flare_cross_stoich.py). Its `plan` mode spends
0 CU and was run on 2 December 2026 on the rebuilt pack. Its `train` mode allocates the GPU: only the coordinator
runs it, and only after the reviewer's pre-run `PASS`.

- **GPU:** L4 only, with no fallback. The rate is 2.33 CU per hour (`colab_client`'s rate). An A100 costs about five
  times as much per hour. A T4 VM has too little RAM and too few CPUs for 10 DataLoader workers.
- **Session:** `fcs-w5`, with its own config file,
  `build/track3_flare_cross_stoich/colab_run/colab/sessions_fcs-w5.json`. The `colab_client` guards apply:
  - more than 1,000 CU left;
  - at most two active sessions.
- **The deadline, in the launcher's own code (W5).** `--max-cu-budget 14` (the default; the plan refuses more than
  15) gives 21,630.9 s at 2.33 CU per hour.
  - A watchdog thread starts before the VM is allocated. At 21,330.9 s it interrupts the work wherever it is (a
    poll, a transfer, a retry, the set-up) with SIGINT.
  - The last 300 s are kept for the release: `colab stop` (at most 180 s), then the usage and sessions audits (at
    most 60 s each). A signal during the release is logged and ignored, so it cannot cut the release short.
  - **Worst case: 21,630.9 s from the watchdog's start = 14.0 CU**, whatever the poll grace (180 s per job),
    the retries of `exec_python` and the transfers take. No outside `timeout` is needed.
  - The one case the launcher cannot bound: `colab stop` itself fails or the local process is killed with SIGKILL.
    Then the VM keeps running until it is stopped by hand (command below). Nothing records a failed `colab stop`:
    `pipeline/colab_client.py` runs it with `check=False`.
- **Signals.** SIGTERM raises the same interrupt as SIGINT. Both go straight to the release, without more downloads.
  A segment that fails for another reason first downloads its log, state and best checkpoint, if the deadline allows.
- **Uploads** (about 2.0 GB; each file's SHA-256 is checked on the VM):
  - the training pack, 1,562.1 MB;
  - the dev04 pack, 17.0 MB;
  - `flare_v2_ema.pt`, 381.3 MB;
  - `s3_arm3_v2.pt`, 67.1 MB;
  - the code bundle (`clean/` and `pipeline/` without results or tests) and the trainer.

  A file over 24 MB goes up in parts on four daemon threads. On an interrupt, the parts still queued are dropped and
  the launcher does not wait for them.
- **Set-up on the VM:** `rdkit==2026.3.3` is installed when the VM has another version, and the set-up fails if the
  version is still different (W6).
- **Segments:** at most 6. Each training segment runs under `timeout -k 30 3000`, and the trainer stops itself 2,640 s
  after its process starts and saves `train_state.pt`.
  - The first segment starts fresh (no `--resume`). Every later segment passes `--resume`, and the trainer refuses it
    unless the state files exist (B3).
  - Before each segment, the launcher shortens its timeout so that the segment's worst case (timeout + 180 s poll
    grace + 300 s poll overrun + 420 s transfers) and the scoring job's worst case (1,800 + 180 + 300 + 300 s =
    2,580 s) still fit before the deadline. It does not start a segment shorter than 900 s.
  - With the 1,500 s set-up estimate, at least 4 full segments fit in the worst case; in practice a segment takes
    about 2,700 to 2,900 s, so 6 may fit.
  - The first batch of every segment checks the bfloat16 anchor against float32 (bounds 0.01 and 0.002) and fails
    the segment above them (W10).
- **Speed and the 60% rule.** GPU speed is not measured. One epoch is 22,939 steps: 1.45 steps per second finish it
  in 6 segments of 2,640 s, and 2.17 steps per second in 4.
  - After each segment the launcher logs the measured rate and projects the share of one epoch it can reach before
    the deadline, after keeping the scoring's time.
  - If that share is under 60%, it stops at once, does not score, releases the VM and records the reason in
    `colab_summary.json` (`stopped_reason`).
  - If the epoch does not finish for another reason, the best EMA checkpoint so far is scored, and the run is marked
    partial.
  - `--max-steps N` caps the run in advance.
- **Training:**
  - one epoch, 22,939 steps of 48 spectra, each with its answer and up to 15 same-formula decoys;
  - AdamW, learning rate 3e-4, 500 warm-up steps, cosine to 10%;
  - EMA 0.999;
  - validation every 2,000 steps. The best EMA checkpoint is chosen by `0.5 * (MRR all + MRR CHO)` on the
    validation panel;
  - at the end, the panel ablation of the last and of the best checkpoint goes into their records. It reads the panel
    six times. The trainer runs it only if it fits in the 240 s that the segment keeps for its closing work (six times
    the closing validation's time, plus 30 s); otherwise the records say `skipped`, and phase 2 runs
    `--panel-ablation` on the checkpoint (it also runs on a CPU, at 0 CU).
- **Scoring:** the best EMA checkpoint on the dev04 pack (`dev04_fcs_scores.parquet`), then, if the deadline allows,
  the same with the stereo-free head input (`dev04_fcs_scores_head_nostereo.parquet`; `--skip-nostereo` turns it off).
- **Expected cost:** 8.04 CU (2.7 h of training, the scoring, 25 min of set-up and transfers). Worst case 14.0 CU.
- **Commands** (from this worktree; the `train` line only after the pre-run `PASS`):

  ```bash
  cd /home/dean/mass-spec-exp-w5-flare-cross-stoich
  .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/colab_train_flare_cross_stoich.py --mode plan
  nohup .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/colab_train_flare_cross_stoich.py --mode train \
      > build/track3_flare_cross_stoich/colab_run/launcher.log 2>&1 &
  ```

  To stop the run early: `kill -INT <pid>` or `kill -TERM <pid>`; both release the VM. Nothing records whether
  `colab stop` succeeded (`pipeline/colab_client.py` runs it with `check=False`), so after the launcher exits, for
  any reason, the coordinator checks
  `colab sessions --config build/track3_flare_cross_stoich/colab_run/colab/sessions_fcs-w5.json`. If `fcs-w5` is
  still listed, the coordinator runs
  `colab stop -s fcs-w5 --config build/track3_flare_cross_stoich/colab_run/colab/sessions_fcs-w5.json`.
- **What comes back** to `build/track3_flare_cross_stoich/colab_run/` (every file SHA-256 checked):
  - from each segment: `status.json`, `train_log.jsonl` (with the bfloat16 gap of the first batch),
    `train_state.pt`, `head_init.pt` and `train_seg<N>.log`;
  - `flare_cross_stoich_best_ema.pt` with its `.record.json` (the health audit, the table movement, `gate_w`, the
    panel ablation, the read scope);
  - `flare_cross_stoich_last_ema.pt` with its `.record.json`;
  - `dev04_fcs_scores.parquet` and `dev04_fcs_summary.json`, and the `_head_nostereo` pair;
  - `score_job.log`, `cu_ledger.jsonl` and `colab_summary.json`.

  After the VM is released, the launcher loads the best checkpoint locally (strict load, backbone SHA-256 checked),
  records its health result, and compares `fcs_anchor` with the cube's `flare_v2_score_fe` on every row
  (`anchor_parity.json`). A checkpoint holds only the head and its initial state: about 14 MB.

## Files outside git

None of these files is in git, and `main` reads none of them.

**The run's outputs and phase 2's channels** (this worktree's `build/track3_flare_cross_stoich/`). No open queue item
names them, and they may be deleted with the worktree.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `colab_run/flare_cross_stoich_best_ema.pt` (the primary checkpoint, step 16,000) | 14,054,405 | `6aeec923a0e0482494f02d9a8ce0921bc44d9b4e8b2e9b321ffe116f72b4f17e` |
| `colab_run/flare_cross_stoich_last_ema.pt` (step 22,939; reported only) | 14,054,405 | `fc7d40de2465dc95ed44e47c16437706d7b2248cf59112f35365f62ce8b22508` |
| `colab_run/head_init.pt` | 7,022,731 | `e9cd1677f943d92603d2e48a805359223523ab6b4e59ea9630381b12c55380dc` |
| `colab_run/train_state.pt` | 28,138,852 | `b29aa511299e1f40952fdbe9eb2fc46a6de5ce45d034f643b0df654311c97a6f` |
| `colab_run/dev04_fcs_scores.parquet` (337,406 rows) | 18,321,011 | `6db153dab39689332cabc503240b9adc955a9f56e4931d449a53dc33d5a7ec9e` |
| `colab_run/dev04_fcs_scores_head_nostereo.parquet` | 18,326,590 | `0a0e6ede96dbbc019fbb1ca84f2dabbb922da6b36337f41e68d666a9cd239be4` |
| `fcs_channel.parquet` (registered as the cube channel `fcs`) | 19,580,645 | `1ebf8483c53aec7b5ef97d306b975fc75ec5a65484c5f7fe31d4cc53156eec06` |
| `fcs_vm_channel.parquet` (channel `fcs_vm`) | 14,174,372 | `5025f6c38c33505889c90283ee63cdb1971191ca42a7a929557745f7f888faa0` |
| `dev04_cube_fcs/` (a copy of the main checkout's `build/dev04_cube/` with the channels `fcs`, `fcs_vm`, `fcs_oof`) | about 250 MB | made again by `phase2_cube.py build-cube`, `posthoc-vm`, `oof-channel` |

**The training pack, installed read-only in the main checkout** by the coordinator on 2 December 2026 at 22:48 UTC:
`/home/dean/mass-spec/build/track3_train_pack_glacier_v1/train_pack/` (10 files, 1,638,536,381 bytes).
`INSTALLED.json` beside it lists each file's path, size and SHA-256. On 3 December all ten files matched it. It is the
input of the open queue items #28 and #14a, so it stays. Its files are the same as the worktree copies listed below.

**The worktree's packs and the read-only inputs**, as listed before the run:

| Path (this worktree unless noted) | Bytes | SHA-256 |
|---|---:|---|
| `build/track3_flare_cross_stoich/train_pack/molecules.parquet` | 52,664,330 | `f02de6b0db022c473cebb4586e190e338b593c7287f5c9ca77c8d2976a997118` |
| `build/track3_flare_cross_stoich/train_pack/spectra_meta.parquet` | 36,121,140 | `655548356fb812657da8ebe44b2282fdc2be4202de8114b7f393839e08a4bafc` |
| `build/track3_flare_cross_stoich/train_pack/peaks_mz.npy` | 952,633,276 | `69d3c016db1969e023306f829428c9719573dc5115d32aed13269ee60927ca2d` |
| `build/track3_flare_cross_stoich/train_pack/peaks_int.npy` | 476,316,702 | `443c3115355a474c62549dbf05c1c1283269c6ebc33edc0569427bef0898c1b4` |
| `build/track3_flare_cross_stoich/train_pack/structures.parquet` | 99,119,774 | `09d735e22d38135df132d69cdfac995faf6ff6f8acbd1d9d4edc6a416fa7d64f` |
| `build/track3_flare_cross_stoich/train_pack/isomer_pools.parquet` | 21,086,418 | `9f41c3d35ddcf5fd3694d3d415ea86de365f545cc028018e91a7bf0fc7daf00c` |
| `build/track3_flare_cross_stoich/train_pack/val_panel.parquet` | 120,660 | `2ac11780176117cad681ec1315e6447782188624b850c08e4ea67d454cbc99cf` |
| `build/track3_flare_cross_stoich/train_pack/banned_keys.txt` | 111,780 | `e820904b77971eca44c7ffbc080cdc1dd50c8946bd74b61a3b6f0b6c1b8b3a6a` |
| `build/track3_flare_cross_stoich/train_pack/dev_answers_trained_on.tsv` (also in git, here) | 354,283 | `a90d990410c72100a6a5f5fe6bf90001a17ebfa66b106a31d7ed4e9b2a77cb77` |
| `build/track3_flare_cross_stoich/dev04_eval_pack/shortlist.parquet` | 10,017,886 | `5de114c15f2083cabd1b6716e12cec0ff64fd6e061e758a84cb50f221b6a70ea` |
| `build/track3_flare_cross_stoich/dev04_eval_pack/spectra.parquet` | 7,767,994 | `f616a02b148506355c6806bf7423874906b7e1b3d3cb1fd57a952a48b868c0b0` |
| `/home/dean/mass-spec/build/flare/flare_v2_ema.pt` (main checkout, read-only input) | 399,870,973 | `4036190d1cfbd2f0622d607a66292a83a5542cfeb6246148ff772fca7780ce0b` |
| `/home/dean/mass-spec/build/glacier/s3_arm3_v2.pt` (main checkout, read-only input) | 70,359,128 | `64efd4b9ecbf91ce9788a7eda15990ff6895a2f3c265811ffe53e1afccb7456a` |

The pack's audit (`leakage_audit.json`, 8,018 bytes, SHA-256
`06a55a920272fb0096c391c5013a3f400e8051981f5687ebc6afec040441e2f9`) is the committed copy here. The dev04 pack did
not change in the rebuild. The packs are made again with one command (about 12 minutes on 5 cores). The build is
deterministic for one seed.

```bash
SWARM_MAX_CORES=5 nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/prepare_pack.py --processes 5
```

`build/track3_flare_cross_stoich/cpu_smoke_real/` holds the outputs of the three-step CPU run. Nothing reads them,
and they may be deleted.

## Decision rule, written before the cube read

Written at 18:31 UTC on 2 December 2026, after the Colab run started (18:30 UTC) and before any score of the trained
head was read. The coordinator set this rule. Phase 2 applies it as written and does not weaken it.

1. **The primary checkpoint** is the best EMA checkpoint that the validation panel chose, as coded
   (`flare_cross_stoich_best_ema.pt`). The last EMA checkpoint is reported only. Nobody chooses between checkpoints on
   the cube.
2. **Health comes first.** The run is failed, and nothing is judged for promotion, if any of these checks fails on
   the saved tensors:
   - a frozen digest changed;
   - a head group, a conditioning table or an unknown row is under its movement threshold;
   - the final `w` is 0 or less;
   - a scalar ends within 5% of a clamp;
   - the anchor parity against the cube's `flare_v2_score_fe` failed;
   - the bfloat16 gap of a segment's first batch is over its bound;
   - a segment restarted silently (from step 0 or from an earlier state).
3. **The gate (Track 3)**, read with `judge.py cube --tier dev04`:
   - the `np_cho` gain is at least `+0.020`, with its 95% interval above zero;
   - `np_chno` changes by at least `-0.005`;
   - there is no fall on `enveda_0_4` and no fall on `timsbench`.
4. **Stereo attribution.** The reviewer measured that 0% to 1.5% of the cube's answers carry stereo marks, against
   22% to 45% of the other candidates. So the head can learn that stereo marks mean a decoy. That is a database prior
   inside a spectral channel. The experiment is kept only if both of these hold:
   - the scoring with stereo stripped from the head's molecule input keeps at least half of the primary scoring's
     gain on `np_cho` and on `enveda_0_4`;
   - the `np_cho` gain is positive among the molecules whose best wrong candidate carries no stereo marks.

   If the gate holds only with stereo visible, the verdict for this experiment is "not kept", and the record reports
   the stereo effect as a finding.
5. **Missing reads.** If the GPU run skips the stereo-free scoring or the panel ablations because of the deadline,
   they are run on a CPU (0 compute units) before any verdict.
6. **The standalone MRR tables** filter `fold != external_check`, as `judge.py` does.

### How the judged read is made (committed at 00:18 UTC on 3 December 2026 in `ea444a1b`, before the cube read)

This fixes the mechanics of the rule above. It was written after the run ended and after the health checks on the
saved tensors, and before any cube read or standalone table of the trained head. It does not change the rule.

- **The judged read is a drop-in.** `fcs_score` takes FLARE v2's slot in the shipped stack: `judge.py cube --tier
  dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --override flare_v2_col='["fcs", "fcs_score"]'`, with the
  judge's default modes (`noref,twins,nolib`) and 10,000 bootstrap draws. The model was built for this slot: its score
  is FLARE v2's own score plus a correction, and its anchor equals the cube's `flare_v2_score_fe` (largest gap
  1.8e-5). Every shipped weight stays as it is (FLARE v2's weight in `combiner_v2`): no weight is fitted, the spectral
  weights shrink by 0%, and no prior is refit. So no out-of-fold fit is needed, and none is run: an added channel with
  a fitted weight would be a second chance at the gate.
- **The cube.** The judge reads a copy of the main checkout's `build/dev04_cube/` in this worktree's `build/`, with one
  channel added through `dev04_cube.register_channel`: `fcs`, aligned to the cube's 396,292 rows, with `fcs_score`,
  `fcs_delta`, `fcs_anchor`, `fcs_score_nostereo` and `fcs_delta_nostereo` on the 337,406 shortlisted rows. The copy
  must pass `dev04_cube.verify_cube`, and an identity read (`flare_v2_col` pointing at `fcs_anchor`) must give a
  difference of about 0 on every slice before the judged read is made.
- **The gain on a slice** is the judge's paired difference of MRR@25 in `noref` mode, the mode its verdict reads.
  `twins` and `nolib` are reported.
- **No fall** on `enveda_0_4` and `timsbench` means a point estimate of at least 0 in `noref`, as the roadmap read
  v3.1's `-0.0088` (interval holding zero) as a fall.
- **The stereo-free read** is the same drop-in with `fcs_score_nostereo`. "Keeps at least half of the gain" means: its
  `noref` difference is at least half of the primary read's on `np_cho`, and at least half on `enveda_0_4`.
- **The best wrong candidate** of a molecule is the highest-placed wrong candidate in the baseline's own `noref`
  ranking (`wave_d_s4_t1a`), so the split does not depend on the head. It carries stereo marks when its SMILES holds
  `@`, `/` or `\`. The split's gain is the primary read's `noref` paired difference on the `np_cho` molecules whose
  best wrong candidate carries no stereo marks, with its 95% interval. "Positive" means a point estimate above 0.
- **The last EMA checkpoint** was not scored on the cube by the run, and it is not scored now.

### A read added after the primary read (committed at 00:23 UTC on 3 December 2026 in `bae66a17`, before it was run)

The primary read and the stereo-free read were made at 00:21 UTC (the identity read at 00:20 UTC). Both fail the gate (`judge/primary_fcs_score.json`,
`judge/nostereo_fcs_score.json`). After them, I measured the spread of the head's score inside each molecule: it is
1.58 times FLARE v2's (0.0618 against 0.0391 on the development folds' shortlists). The drop-in kept FLARE v2's
channel scale in `combiner_v2`, so it gave this channel about 1.58 times FLARE v2's weight. Model-health gate 4
(`AGENTS.md`) asks for a calibration of scale when two scores differ by more than 1.25 times, and the earlier Track 3
drop-in (`pipeline/results/track3_cho_flare/`, `flare_cho_vm`) matched each molecule's mean and spread to FLARE v2's
for this reason. The mechanics above missed this.

So one more read is made, and it is labelled as added after the primary read: the same drop-in with the head's score
matched, molecule by molecule, to FLARE v2's mean and spread (`variance_matched_blend(flare_v2_score_fe, fcs_score,
w_new=1.0)`, the function of `track3_cho_flare/eval_cho_flare_cube.py`, loaded from that file), and the same for the
stereo-free score. It uses no answer and fits nothing. It does not replace the primary read, and it cannot make the
experiment "kept" by itself: if it passes the gate where the primary read failed, the record says so and the user
decides.

### The reviewed plan's read, made after I found I had left it out (committed at 00:26 UTC on 3 December 2026 in `06577fee`, before it was run)

The reviewed plan (Phase 2, step 4, as passed on `69e24101`) and the hypothesis say "an added channel", with its
weight at least 0 and chosen out-of-fold over 5 folds. The mechanics I wrote at 00:18 UTC replaced it with the drop-in
and said that no out-of-fold fit would run. That was my change, and it was not the plan the reviewer passed. So the
reviewed plan's read is made too, as follows, written before it is run:

- **The added channel** is the head's correction `fcs_delta` (the head's score minus FLARE v2's, already centred in
  each formula group). The anchor is FLARE v2 itself, which the stack already holds, so adding `fcs_score` would count
  FLARE v2 twice. The channel enters through FLARE v2's slot as `flare_v2_score_fe + c * fcs_delta`. `combiner_v2` is
  linear in the slot, so this adds `fcs_delta` with the weight `c` times FLARE v2's, and nothing else changes. `c = 1`
  is the primary drop-in; `c = 0` is the baseline.
- **The grid of `c`** is `0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0` (all at least 0).
- **Out of fold:** for each fold `k` of 0 to 4, `c_k` is the grid value with the highest mean reciprocal rank (`noref`,
  places 1 to 25) over the cube's molecules of the other four folds, all four development datasets together (ties go
  to the smaller `c`). Each molecule is scored with its own fold's `c_k`. The column is registered as the channel
  `fcs_oof` and read with `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a`.
- The same is done with `fcs_delta_nostereo` for the stereo attribution.
- The gate and the stereo conditions of the decision rule apply to this read as to the primary read.

## Accepted warnings of the second pre-run review

The second pre-run review returned `PASS` on `69e24101` and accepted these warnings. The pre-merge review checks them
against the run's outputs.

1. An interrupt (SIGINT, SIGTERM or the deadline's watchdog) writes no `colab_summary.json`.
2. A failed health check does not give a non-zero exit code or a failed status at the top level. The failure is in
   the checkpoints' `.record.json` (`health.passed`, `health.failures`) and in `colab_summary.json` (`best`).
3. The training DataLoader has no timeout.
4. The compute rate of 2.33 CU per hour for an L4 is assumed (`colab_client`'s rate), not measured.
5. 13 training molecules have a tautomer of their own compound among their decoys.
6. The `stoich_cat` embeddings get weight decay.
7. `--resume-local` does not upload the best checkpoint again.
8. The dev04 pack also scores 32 molecules whose fold is `external_check`. The judge drops them, and so do the
   standalone tables (decision rule, point 6).

## Known faults of the launcher, not fixed

The experiment is dropped, and its launcher (`colab_train_flare_cross_stoich.py`) will not run again. The
coordinator decided on 3 December 2026 that these five faults are recorded and not fixed. None of them is fixed on
this branch. **Anyone who reuses this launcher or its trainer must fix all five first.**

1. **The watchdog depends on SIGINT.** At the hard deadline, `Deadline` sends SIGINT to the launcher's own process.
   The VM is released only if the main thread turns the signal into `KeyboardInterrupt` and reaches
   `ColabSession.__exit__`. If the main thread is blocked in a call that does not return to Python, or if some code
   catches the interrupt, the VM stays allocated past the budget. The fix: a second stage in the watchdog thread that
   runs `colab stop -s <name>` with the session's config itself when the release has not started a short time after
   the SIGINT, and then ends the process.
2. **An interrupt writes no summary.** On an interrupt or an error, the exception leaves `run_train` before
   `_after_release`, so no `colab_summary.json` is written. The fix: write the summary, with a status at its top
   level, on every path out of `run_train`.
3. **A failed health check exits with code 0.** The trainer writes `health.passed` and `health.failures` into the
   checkpoint's `.record.json`. Its `main` returns 0 whenever the run finished. The launcher copies the health result
   into `colab_summary.json` (`best`), but it gives no non-zero exit and no failed status at the top level. A failed
   anchor parity (`anchor_parity.json`, `passed: false`) is treated the same way. The fix: a top-level status, and a
   non-zero exit from the launcher when the health check or the anchor parity fails.
4. **The training DataLoader has no timeout** (`torch.utils.data.DataLoader` in `train_flare_cross_stoich.py`). A
   worker that hangs, as in the Numba deadlock of the section "Disagreements", item 6, holds the segment until the
   remote `timeout` ends it. The fix: pass `timeout=` to the loader when it has workers.
5. **The compute rate is 2.33 units an hour instead of 2.73.** `budget()` takes the L4 rate from `colab_client`
   (`APPROX_CU_PER_HR["L4"] = 2.33`). This run measured about 2.73: 5.28 hours cost about 14.4 units. At 2.73 units
   an hour, the launcher's worst case of 6.0 hours (21,631 s) is about 16.4 units. That is above the planned 14.0 and
   above the hard cap of 15. The fix: use the measured rate (or the larger of the two) in `budget()`.

## Phase 2 (after the run)

Phase 2 followed the decision rule above. Its results are at the top of this page. This is the plan as it was
written before the run; the sections after the decision rule say where the reads departed from it.

1. Check the six model-health gates on the saved tensors of `flare_cross_stoich_best_ema.pt`:
   - movement of each head group, and of each table and unknown entry against its threshold (`table_movement`);
   - frozen digests unchanged;
   - `delta_gate` above 0 (`gate_w`);
   - every scalar's distance from its clamp;
   - the record's first-gradient steps, the bfloat16 gap of each segment's first batch, and no silent restart;
   - the panel ablation: removing the stoichiometry tokens or the structure classes must lower the panel's MRR, or
     the table carries no information. If the run skipped it, run `--panel-ablation` on a CPU first.
2. Check `anchor_parity.json`: `fcs_anchor` against the cube's `flare_v2_score_fe` on all rows, within 1e-4.
3. Write the standalone MRR@25 table (np_0_4, enveda_0_4, timsbench, np_cho, np_chno, gnps_0_4, dev_pubchem_only)
   beside FLARE v1 and v2, on the cube's molecules only, with `fold != external_check`. Stop if np_cho is at most
   `0.3178`.
4. Add `fcs_score` (and `fcs_delta`) as a channel to `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:
   - 0% shrinkage of the spectral weights;
   - weight at least 0;
   - weight chosen out-of-fold over 5 folds;
   - no refit of priors;
   - no CASMI read.
5. Split the gain by whether the best wrong candidate carries stereo marks, and compare the scores with the
   stereo-free head input (W3), as point 4 of the decision rule says. If the run skipped the stereo-free scoring,
   run it on a CPU first.
6. Report the correlation of the head's correction (`fcs_score - fcs_anchor`) with the cube's GLACIER v2 channel
   (W4).
7. Write the verdict, `summary.json` and the graveyard line (proposed in the report) from the judge's record. Read
   the model only within the scope stated at the top of this page.

## Disagreements between the brief or the documents and the live state

1. **The path of `subformula.py`.** The brief says `pipeline/isomer_rank/subformula.py` exists on older branches.
   It existed only as `pipeline/spectra/subformula.py` on `exp-w3-subformula-stoich`. It now lives at the brief's
   path.
2. **The 814k simulated set.** The simulator factory's output is not on this box. The pack uses the on-box GLACIER v1
   simulations of the same 831,511 structures: 805,342 molecules and 2,416,026 spectra after the bans and filters.
   Nothing was trained on a subset of it. It differs from FLARE v2's set in simulator, instrument, polarity and
   energies (section "Training data").
3. **`attention_mask_mode="keys"`.** The code's name for this mode is `key`.
   - The new head uses `key`.
   - The frozen FLARE v2 must keep `legacy_query`, the masking it was trained with. Switching it changes FLARE v2's
     scores, so the anchor would no longer be FLARE v2.
   - The fix already sits behind a flag in `pipeline/flare/_dreams.py`, so no shared code was changed.
4. **The earlier FLARE-Cross record** ([`track3_flare_cross`](../track3_flare_cross/README.md); graveyard
   `flare-cross-v2-02dec`).
   - The record says it was warm-started from FLARE v2 with `attention_mask_mode="keys"`. In that mode the encoder
     is no longer FLARE v2, so that run never had FLARE v2 as its starting point or anchor.
   - The graveyard says it trained "on 98k real + 120k sim" spectra. It took 1,282 steps of 32 x 2 (gradient
     accumulation), which is about 82,000 samples. Its pack held 512,159 spectra.
5. **FLARE v2's logit scale.** It finished at `99.994`, within 0.006% of its clamp of 100. That breaks health gate 2
   for the shipped checkpoint, though the checkpoint is not trained here. This head does not learn that scale: it
   uses it as a fixed constant in the main loss.
6. **`pipeline/threading_guard.mp_worker_initializer` deadlocks forked PyTorch DataLoader workers** whose parent has
   run PyTorch's OpenMP kernels.
   - Its `numba.set_num_threads` call launches Numba's thread pool in the forked child.
   - The first CPU run of the real training loop hung on this: both workers waited forever inside the first torch
     reduction.
   - The trainer now uses `configure_worker_threads(1, set_numba=False)`, which is safe because its Numba kernels are
     serial.
   - `test_forked_dataloader_workers_after_parent_forward` shows the hang with the old initializer and passes with
     the new one.
   - Other trainers that pass `mp_worker_initializer` to a forked DataLoader may hang the same way, on a paid GPU.
     `threading_guard.py` belongs to no one worker. A proposed fix: skip the Numba call when the process is a forked
     child (or when `numba` is already imported), or document that forked workers must use `set_numba=False`.
7. **The validation panel lost its real timsTOF slice.** B2 keeps development answers off the panel, and nearly every
   real timsTOF molecule is one. The panel now holds real spectra of other instruments only.
