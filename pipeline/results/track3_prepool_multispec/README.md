# PrePool-MultiSpec (Deep Research idea #17), `exp-w5-prepool-multispec`

> **Status update (3 December 2026):** The coordinator's stop below was **overruled by the user on 2 December 2026** (the workstream gate decides when a change is *kept*, not when an idea is worth trying). Phase 1 code, pack builder, trainer, Colab launcher, and tests were built and reviewed up to commit `895b449d` (one open pre-run blocker remained: bounding checkpoint download time via `download_bounded` + checking trainer status in `_after_release`/evaluation). Work was paused at unfinished, untested WIP commit `a79fa8a6` on branch `exp-w5-prepool-multispec` (0 GPU CU used; training pack remains in its worktree). Do **not** launch a GPU session from `a79fa8a6` without finishing the `download_bounded` fix, testing, and passing a fresh narrow pre-run review.

## Outcome: Phase 0 audit (2 December 2026; stop later overruled)

**Not kept.** The coordinator stopped the experiment before the GPU run on 2 December 2026. It used 0 compute units, and
the model was never trained (the summary's verdict is `INCONCLUSIVE` for that reason). **The pre-set Phase 0 stop rule
did not trigger:** it read the ranker's own score. **The coordinator stopped the experiment on the stack reading of the
same audit,** which is the stronger evidence.

**The reason.** A choice of the best single spectrum per molecule that uses the labels (an oracle, not a model) gains
**+0.0922** on `np_cho` in the ranker's own score (+0.078 to +0.107; 258 molecules up, 0 down). Put in place of the four
ranker columns and read through the frozen stack by the judge, the same oracle moves `np_cho` by only **+0.0117**
(+64/−7; 95% interval +0.0061 to +0.0178, references hidden). The upper end of that interval is under the Track 3 gate
of +0.020. On Enveda natural products it reads **−0.0015** (+3/−1). A trained residual on ranker B would have to
beat a label-using oracle by about 1.7 times through the stack to pass. The judge records:
[`phase0_judge_oracle_single.json`](phase0_judge_oracle_single.json) (the best single spectrum),
[`phase0_judge_oracle_polarity.json`](phase0_judge_oracle_polarity.json) (the better polarity) and
[`phase0_judge_refused.json`](phase0_judge_refused.json) (the zero control: the cube's own values written through the
same path, 0.000 on every slice in both modes). All three ran with `--no-log`.

### What this means for other ideas that improve only the ranker's channel

The queue's #28 and #14a also train the contrastive ranker or its encoder. The conversion measured here, from a gain in
the ranker's own MRR@25 to a gain of the frozen stack (`wave_d_s4_t1a`, combiner locked):

| Oracle and slice | Ranker's own gain | Stack, `noref` | Stack, `nolib` | Kept by the stack (`noref`) |
|---|---:|---:|---:|---:|
| Best single spectrum, `np_cho` | +0.0922 | +0.0117 (+64/−7) | +0.0152 | 0.13 |
| Best single spectrum, `np_0_4` | +0.0892 | +0.0095 | +0.0120 | 0.11 |
| Best single spectrum, `enveda_0_4` | +0.1028 | −0.0015 (+3/−1) | +0.0005 | none |
| Best single spectrum, `timsbench` | +0.1922 | 0.0000 | 0.0000 | none |
| Better polarity, `np_cho` | +0.0867 | +0.0084 | +0.0101 | 0.10 |

Three things limit the conversion:

- **The ranker's share of the locked combiner.** In `combiner_v2` the ranker is 0.20 of the spectral term, against
  GLACIER v2 0.37, FLARE v2 0.24 and FLARE v1 0.18 (`pipeline/results/combiner_v2/combiner_v2.json`,
  `global_weights`). With the combiner locked, a change to the ranker alone moves a fifth of the spectral evidence.
- **The other channels already order the same molecules.** The stack is at 0.632 on `np_cho` where the ranker alone is
  at 0.392. Of the 258 `np_cho` molecules that the oracle lifts in the ranker's own rank, only 64 move in the stack:
  for most of them GLACIER and FLARE already decide the order. On Enveda the stack already puts 124 of 168 molecules at
  place 1, and the oracle changes 4.
- **The library.** With the library off (`nolib`) the stack keeps more of the gain (`np_cho` +0.0152 against
  +0.0117), so library promotions absorb part of the rest.

So a change to the ranker's channel alone needs about 0.16 in the ranker's own score on `np_cho` to reach +0.020
through the stack, which is more than this label-using oracle gives. Such an idea should first read a label-using
oracle of its own channel through the judge's cube, and should not take a GPU when that interval's upper end is under
the gate. A change that also refits the combiner is outside the locked-combiner rule and is a different experiment.

### Proposed graveyard line (for the integrator)

```json
{"id": "prepool-multispec-ranker-02dec", "date": "2026-12-02", "track": "track3", "idea": "PrePool-MultiSpec (Deep Research Idea #17): concatenate the top peaks of all K spectra of a molecule (K up to 8) before ranker B's 7-layer DreaMS encoder, with per-peak adduct, polarity, energy and slot tokens and a cross-spectrum mass-shift attention bias, as a zero-gated residual on the contrastive ranker's channel", "verdict": "DEAD", "evidence": "Phase 0 on folds 0-4 (dev04 cube, wave_d_s4_t1a frozen): a label-using choice of the best single spectrum per molecule gains +0.0922 (+0.078 to +0.107) on np_cho in the ranker's own MRR@25 (258 molecules up, 0 down), but put in place of the four ens4 columns through the frozen stack it reads np_cho +0.0117 (+0.0061 to +0.0178; +64/-7), np_0_4 +0.0095, enveda_0_4 -0.0015 (+3/-1), timsbench 0.0000 (noref; nolib np_cho +0.0152); the polarity oracle reads np_cho +0.0867 own and +0.0084 through the stack; the zero control reads 0.000 everywhere. Stopped before the GPU run, 0 CU; the model was never trained", "why_failed": "The stack keeps about an eighth of the ranker channel's own gain on np_cho (0.0117/0.0922 = 0.13; 0.11 on np_0_4; nothing on Enveda or TIMS Bench): the ranker is 0.20 of the locked spectral combiner (GLACIER v2 0.37, FLARE v2 0.24, FLARE v1 0.18), the other channels already order most of the molecules it would fix (only 64 of the 258 molecules the oracle lifts move in the stack), and library promotions take part of the rest. To pass +0.020 a trained residual would have to beat a label-using oracle by about 1.7 times through the stack. The pre-set Phase 0 rule read the ranker's own score and did not trigger; the coordinator stopped the experiment on the stack reading", "rule": "Do not train a replacement or residual for the contrastive ranker's channel alone to pass the Track 3 gate while combiner_v2 is locked: a perfect best-single-spectrum choice gains +0.092 in the ranker's own score and only +0.0117 on np_cho through the stack (-0.0015 on Enveda). Before any GPU run on one channel, read a label-using oracle of that channel through the judge's cube and stop when its interval's upper end is under the gate", "ref": "pipeline/results/track3_prepool_multispec/README.md"}
```

### Two facts for the integrator that other experiments need

- **The cube's views keep at most 3 spectra per molecule,** while production and the placeholder test go up to 9. The
  placeholder `data/competition/test.parquet` on this box has 400 molecules and 1,213 spectra: mean K 3.03, K ≥ 2 for
  86%, both polarities for 24%, all timsTOF (Phase 0, (a)). No record measures the hidden test's K. Any multi-spectrum
  idea read on the cube sees fewer spectra per molecule than it would at submission.
- **`pipeline/colab_client.py` prices an L4 at 2.33 compute units an hour; the measured rate is 2.73.** Budgets made
  with the client's table are about 15% low.

### Phase 1: built, never run on a GPU

The Phase 1 material below (the model, the pack builder, the trainer, the Colab launcher, the cube evaluation and
their 22 tests) stays on the branch `exp-w5-prepool-multispec` as built and tested, never run on a GPU, so that it can
be picked up if the stack's weights ever change. The training pack in this worktree's `build/` was not kept: it
rebuilds in about 4 minutes (`prepare_pack.py --processes 4`).

## The hypothesis

The shipped ranker (`ens4_AB_ema`) embeds each spectrum of a molecule alone and averages the cosines. The idea:
concatenate the raw top peaks of all K spectra of a molecule (K from 1 to 8) before the 7-layer DreaMS encoder, so
that attention runs across spectra at the peak level; add per-peak tokens for adduct, polarity, collision energy and
spectrum slot, and a cross-spectrum mass-shift attention bias; start as a zero-gated residual over the frozen ranker,
so that K = 1 stays bit-exact. Research estimate: +0.006 to +0.015.

The earlier `track3_multispec_setformer` (graveyard, `DROP`) pooled the frozen per-spectrum embeddings after the
encoder and read near `ens4` (within-molecule Spearman 0.86). Here the spectra meet before the encoder, at the peak
level, and the encoder itself is fine-tuned, as a residual over ranker B.

## Phase 0: the headroom audit

Script: [`phase0_headroom.py`](phase0_headroom.py) (committed with its stop rule before the run). Record:
[`phase0_headroom.json`](phase0_headroom.json), with the three judge reads `phase0_judge_*.json`. Folds 0 to 4 only,
references hidden (`noref`) and library off (`nolib`); the cube `build/dev04_cube` and its frozen baseline
`wave_d_s4_t1a`. "Ranker's own reciprocal rank" means MRR@25 of the shipped `ens4` score (`zscore_mean`) alone, over
the cube's candidate rows. The recomputed cosines match the cube's within 5.4e-7 (120,326 rows; same place for 99.8%
of molecules).

**(a) Spectra per molecule (K).** The cube's view keeps at most 3 spectra per molecule.

| Set (folds 0 to 4) | Molecules | Mean K | K ≥ 2 | Both polarities | Several adducts | Several energy settings |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 2.52 (4.27 with up to 8) | 86.3% | 50.6% | 61.3% | 60.1% |
| TIMS Bench plant standards | 17 | 2.59 | 88.2% | 17.6% | 58.8% | energy unknown |
| Public natural products, cube molecules | 844 | 2.55 | 81.6% | 57.7% | 66.5% | 66.6% |
| `np_0_4` / `np_cho` (cube slices) | 1,029 / 717 | | 82.5% / 83.3% | 55.9% / 59.6% | | |
| The placeholder `test.parquet` on this box | 400 | 3.03 | 86.3% | 24.3% | 27.0% | 85.3% |

The hidden test's K is not in any record of the repository. The placeholder test file is 1,213 rows of the enveda-180
training library (all timsTOF; energies 60, 40, the merged 20,40,60 and 20 eV); K there goes up to 9.

**(b) Where the ranker loses** (ranker's own reciprocal rank, `np_cho`, 717 molecules): K = 1 (120 molecules) 0.344
against K ≥ 2 (597) 0.402, difference +0.059 (−0.019 to +0.135); one polarity (290) 0.348 against both (427) 0.423,
+0.074 (+0.017 to +0.131). 82% of the lost score is in molecules with K ≥ 2 and 57% in molecules with both polarities.

**(c) The best single spectrum against the fused ranker** (paired, every molecule; K = 1 adds 0; a heuristic
ceiling, not a bound):

| Slice | Ranker's own RR: fused | Oracle | Difference (95% interval) | Stack through the judge, `noref` | Stack, `nolib` |
|---|---:|---:|---|---|---|
| `np_cho` | 0.392 | 0.485 | **+0.0922** (+0.078 to +0.107) | **+0.0117** (+0.0061 to +0.0178) | +0.0152 (+0.0091 to +0.0220) |
| `np_0_4` | 0.400 | 0.489 | +0.0892 (+0.078 to +0.101) | +0.0095 (+0.0054 to +0.0139) | +0.0120 |
| `enveda_0_4` | 0.459 | 0.562 | +0.1028 (+0.074 to +0.136) | **−0.0015** (−0.0089 to +0.0035) | +0.0005 |
| `timsbench` | 0.392 | 0.584 | +0.1922 (+0.063 to +0.338) | 0.0000 | 0.0000 |
| `np_chno` | | | | +0.0050 | +0.0050 |

The stack read replaces all four ranker columns by the oracle's per-row cosines, scaled to each molecule's spread
(`match_scale`), with the combiner and priors frozen. The control channel (`refused`, the cube's own values written
through the same path) reads exactly 0.000 on every slice in both modes. In the ranker's own terms, the fused score
beats every single spectrum for 89 of the 597 `np_cho` molecules with K ≥ 2, and loses to the best one for 309.

**(d) Both polarities** (`np_cho`, 427 molecules with both): the two polarities' rankings disagree about place 1 for
375; exactly one polarity is right for **101** (positive 61, negative 40); both are right for 25 and neither for 301.
The fused ranker is right for 66 of the 101. The polarity oracle reads +0.0867 in the ranker's own terms and +0.0084
(+0.0040 to +0.0134) through the stack (`noref`).

**(e) Training data.** After the bans (16,544 keys; both keys of every molecule): 1,842,752 real spectra of 261,177
molecules, 94% with K ≥ 2, 35% (90,726) with both polarities, 87% with several energy settings. 182,939 of these
molecules are timsTOF (the enveda-180 library). Only 11,892 are CHO. Simulated: GLACIER v1 (`[M+H]+`, QTOF, 20, 35 and
60 eV) for 831,110 structures after the bans. GLACIER v2's negative-mode stores (33,635 structures) are the shipped
scorer's caches of candidate structures, not a training set. The research report's 814k simulated set (timsTOF,
positive and negative and formate) is not on this box.

**Stop rule** (fixed before the run): stop if the ceiling of (c) on `np_cho` is under +0.020 in the ranker's own
reciprocal rank AND fewer than 40 `np_cho` molecules have exactly one polarity right. Read: +0.0922 and 101.
**Not stopped.**

## Phase 1: the design (built, never run on a GPU)

**The model** ([`pipeline/isomer_rank/prepool_multispec.py`](../../isomer_rank/prepool_multispec.py), schema
`prepool_multispec/v1`). It imports the shipped modules and edits none of them.

- **Encoder.** A trainable copy of ranker B's spectrum tower (`ranker_v2_v2_B_best_ema.pt`, the DreaMS backbone, 7
  layers, d = 1024) runs over the concatenated tokens of up to 8 spectra: a budget of 256 tokens, each spectrum's top
  `min(100, 256 // K − 1)` peaks plus its precursor row. Key masking for padding (the fixed attention path).
- **Per-token tables** added to every token, all zero at the start: adduct (52 rows), polarity (3), collision energy
  (31 bins, multi-hot), spectrum slot (8). B's own condition tokens are added to each precursor row as in B.
- **Mass-shift bias.** Per head, two zero-initialised weights on two kernels exp(−d²/2σ²), σ = 0.01 Da: the same m/z
  in two spectra, and the carrier shift between them (from the adduct table for singly charged monomers, else the
  precursor difference). Added to the attention logits beside B's own pairwise bias.
- **Pooling and the residual.** The precursor rows' states, weighted by the shipped adduct weights, give h. With ebar
  the shipped pooled direction of B's per-spectrum vectors and t a candidate's structure vector:
  `delta = t·normalize(ebar + G h) − t·normalize(ebar)`, with the gate G (d × d) at zero. The score is
  `s_B + delta`. A molecule with fewer than two used spectra gets delta = 0 (`k1_mode = "base"`).
- **K = 1 is bit-exact,** and the whole score is bit-exact with the gate at zero: tested on real cube rows of Enveda
  natural products against the shipped `contrastive.cosines` in the same process.

**The training pack** ([`prepare_pack.py`](prepare_pack.py); CPU; record [`leakage_audit.json`](leakage_audit.json)).

- **Groups.** A group is the spectra of one molecule on one instrument class, 2 to 8 spectra, each
  (polarity, adduct, energy) combination first. Real groups: 89,250 for training (from 252,769 available: 45,000 timsTOF and 45,000 from the other instruments before the decoy check; 70,191 with both polarities; 17,095 CHO; 50,610 with 8 spectra), chosen in each half with both polarities first, then several adducts or energies, CHO molecules first inside each level. Simulated groups: GLACIER v1 at 20, 35
  and 60 eV, one group of three spectra per structure (the multi-energy replay): 28,097 (29,081 structures read in a fixed random order of the store's parts; 919 not parsable or charged, 984 with fewer than 3 decoys).
- **Decoys.** Same-formula structures from the isomer index, one per 14-character block, annotated first, then
  PubChem at random, up to 64 per formula. Their Morgan count fingerprints are stored sparse.
- **Validation panel.** The real groups of 2,750 molecules that ranker B never trained on: the first 2,800
  keys of B's own split order (B kept the first 3,000 as its validation molecules). A bound checks it: with a subset of
  B's bans rebuilt from its preparation script, the last of the 2,800 keys sits at place 2,895 or earlier in
  B's order, under 3,000. B chose its best checkpoint on these molecules; it never trained on them.
- **Bans and leakage.** Every answer of the four development datasets (all folds and `external_check`; `metric_key`
  and `plain_ik14`), the held-out list `final_slice_t1` with its aliases, the frozen exclusion lists and the identity
  registry (`pipeline.flare.data.build_banned_key_set`; `verify_banned_keys_cover_holdouts` passes). Both keys of every
  molecule. Every check of the audit reads 0: banned or development-answer blocks among the structures, held-out
  blocks, validation blocks in training groups or training pools, formula keys not `uint64`, CASMI files read.

**The trainer** ([`train_prepool_multispec.py`](train_prepool_multispec.py)).

- **No frozen model runs in training.** The `cache` stage runs B's two frozen towers once, at the start of the
  session, over every spectrum and every structure of the pack (float32 with TF32; structure vectors rounded through
  float16 as the shipped ranker does), and mines each training group's 47 hardest decoys under B's own score. The
  `train` stage reads the caches from host memory; only the PrePool encoder and the gate run.
- **Loss.** Per item: the answer and 31 decoys drawn from the group's 47 hardest; logits `(s_B + delta) / T`, T fixed
  at B's converged temperature (0.0101); cross-entropy on the answer. An item uses K' of the group's spectra
  (2 ≤ K' ≤ min(K, 8)), random slots, and condition dropout on the encoder's input (adduct 0.10, ionization mode 0.05,
  energy 0.10; the polarity token reads "unknown" only when the adduct and the mode are both dropped, because the
  adduct carries the polarity). 30% of items are simulated groups. The shipped adduct weights (`formate_equal`, an
  adduct outside the table weighing 1) weigh the spectra everywhere.
- **Schedule.** 9,000 steps of 48 items; AdamW; learning rates 1e-5 (encoder), 1e-4 (new tables), 1e-4 (gate); 300
  warm-up steps, then cosine to 10%; clipping at 1.0; EMA 0.999; bfloat16 on an L4 (float16 with a gradient scaler on
  a T4). Validation every 1,000 steps on the panel with each group's whole pool (up to 65 candidates). The best EMA by
  validation gain over B is the checkpoint read on the cube.
- **Health gates in the record** (`prepool_best_ema.record.json`): relative weight movement per module group (each
  encoder layer, the front end and B's condition tokens must move ≥ 1%; every zero-initialised group must leave
  zero); the norms of every conditioning table, unknown rows included; the scalars (T is fixed, nothing is clamped);
  the gradient norm of every group at step 1 (only the gate, by design) and at step 20 (every group: the run stops if
  one has none). Step-0 validation must read a gain of exactly 0. No silent restart: a fresh run refuses a directory
  with a saved state, and `--resume` refuses one without.
- **Speed check.** After 100 steps the trainer times steps 20 to 100, prints `SPEED_PROJECTION`, and either
  continues, shortens the run to the steps that fit its time limit (if at least 60% of the plan fit), or stops.
- **Checkpoints kept.** The best EMA (`prepool_best_ema.pt`, about 390 MB in float32, with its `.record.json`) and the
  last EMA (`prepool_last_ema.pt`, the same size, with its record); both are downloaded. The resume state
  (`train_state.pt`, about 1.6 GB: weights, optimiser, EMA, initial weights) is written every 2,000 steps on the VM and
  not downloaded: the plan is one session without segments, and a resume would need a new session and the same
  uploads again.

**The CPU smoke run** (real B checkpoint, a pack of 594 real and 139 simulated training groups and 96 validation
groups built by the same script; `build/track3_prepool_multispec/smoke/`):

- the cache stage: 4,821 spectra in 408 s on 4 threads, 49,891 structures in 4 s; ranker B puts the answer above its
  whole pool for 66% of the training groups, with 1.6 decoys at or above the answer on average (the reason for mining);
- 12 training steps (batch 4, 32 candidates): 2.9 s per step on the CPU; step-0 validation gain exactly 0 (B alone
  0.894 on the panel with each group's whole pool); at step 1 only the gate has a gradient, at step 3 every group has
  one; the speed projection printed; best and last EMA checkpoints and their records written; the gate's norm grew
  from 0 to 0.29 and the mean |delta| to 0.005 in 12 steps.

## The GPU plan (never run)

[`colab_prepool_multispec.py`](colab_prepool_multispec.py), on `pipeline/colab_client.py`.

- One session, `-s ppms-w5`, its own config file; L4, with T4 as the only fallback; colab_client's guards (balance
  above 1,000 compute units, at most two active sessions).
- **Session limit: 2.0 hours, 5.46 compute units at 2.73 per hour.** A watchdog sends SIGINT at the limit less a
  5-minute release reserve; SIGTERM becomes the same clean stop; the VM is released (`colab stop -s ppms-w5`) on
  success, failure, SIGINT and SIGTERM; `colab_summary.json` is written on every path.
- Every remote command runs under `timeout -k 30 <s>`, s ≤ 3,300 (the cache job 1,500 s; the training job up to
  3,300 s, with the trainer's own clock 300 s shorter). Transfers are chunked and SHA-256 checked.
- **The speed check in the launcher:** it reads the trainer's projection from the VM, prints the projected end of the
  session and its compute units at 2.73 per hour, and kills the job and releases the VM when the projected session
  passes 2.0 hours.
- **Expected cost: about 95 minutes, 4.3 compute units at 2.73 per hour; worst case 2.0 hours, 5.46 compute units.** Basis: allocation, set-up and the uploads (ranker B's checkpoint 405 MB and the pack 771 MB before gzip, at the 1.2 to 2.1 MB/s that the sibling run measured) about 15
  minutes; the cache job about 10 minutes (B's spectrum tower ran at 12 spectra per second on 4 CPU threads; an L4 is
  expected to run it about 100 times faster); training 45 minutes (9,000 steps at an expected 0.25 to 0.3 s per step,
  plus nine validations); downloads and the release about 10 minutes. The first 100 steps replace this estimate with a
  measurement.
- **What was given up to stay under 2 hours:** one seed; no ablation (no run without the mass-shift bias or without
  the tokens); about 3.6 passes over the pack; training on top of B alone, not on top of the four-checkpoint ensemble;
  at most 8 spectra and 256 tokens per molecule; no simulated negative-mode replay (the set is not on this box); the
  validation panel is 2,800 molecules.

The exact command (the coordinator, after the reviewer's pre-run `PASS`):

```
cd /home/dean/mass-spec-exp-w5-prepool-multispec
.venv/bin/python -I pipeline/results/track3_prepool_multispec/colab_prepool_multispec.py --mode plan
.venv/bin/python -I pipeline/results/track3_prepool_multispec/colab_prepool_multispec.py --mode train -s ppms-w5 \
    --config build/track3_prepool_multispec/colab_run/colab/sessions_ppms-w5.json
```

After it, on the CPU: `.venv/bin/python -I pipeline/results/track3_prepool_multispec/eval_prepool_cube.py` (at most 4
threads and 4 processes).

## The decision rule (fixed before any read of the model on the cube; never used)

Written into [`eval_prepool_cube.py`](eval_prepool_cube.py) (`DECISION`) before the run.

- **Primary checkpoint:** `prepool_best_ema.pt`, the best EMA on the internal validation panel (molecules B never
  trained on), chosen on that panel alone. A read of the last EMA on the development folds, if one is made, is
  exploratory and labelled so: choosing a checkpoint by its reading on the folds would be tuning on them.
- **How the score enters the stack.** The residual `delta` is computed in B's space. Primary channel `prepool_ens4`
  (the idea's "zero gate over the frozen ens4"): every one of the four ens4 columns becomes
  `c_j + delta · sd_j / sd_B`, sd being the per-molecule sample standard deviation over the molecule's finite rows,
  so that each column moves by the same number of its own standard deviations; then the shipped `zscore_mean`.
  Secondary channel `prepool_b`, reported only: `cos_B_ema + delta` in B's column alone (about a quarter of the
  ranker term's weight). No combiner weight and no prior is refitted: the variance ratio stays locked. A molecule with
  fewer than two used spectra keeps the cube's values bit for bit.
- **The Track 3 gate,** read in `noref` on the primary channel: `np_cho` ≥ +0.020 with the 95% interval above 0;
  `np_chno` ≥ −0.005; no fall on Enveda natural products (`enveda_0_4`) and no fall on TIMS Bench plant standards
  (`timsbench`), a fall being any paired difference below 0.000; the judge's `KEEP`; the six health gates; the
  reviewer's two gates. A control channel (delta = 0) must read exactly 0.
- A run that stops early (the speed check or the time limit) is read only if its best checkpoint passed the health
  gates, and the record says it was partial.

## Tests

[`pipeline/tests/test_prepool_multispec.py`](../../tests/test_prepool_multispec.py), 22 tests:

- the layout (token budget, rows, slots, conditions, the carrier shift, polarity);
- the zero gate gives exactly zero delta for every K; at initialisation only the gate has a gradient, and it is not
  zero; once the gate is open every table, every unknown row, the slot table and both shift kernels get a gradient;
  `k1_mode = "base"` keeps one-spectrum molecules exact with an open gate; padding does not change the output;
- the movement report, the checkpoint round trip (strict; B's SHA-256 and the mask mode checked) and the health
  fields;
- **real cube rows:** K = 1 and the whole score with the gate at zero are bit-exact against the shipped ranker B
  (skips when B or the cube is not installed);
- the trainer on a tiny model and pack: cache, training, the health record, step-0 gain 0, no silent restart in
  either direction, a resume at the saved step; the speed decision (continue, shorten, stop); the hard decoys in B's
  own order; the shipped adduct weights; the code bundle run as on the VM;
- the launcher: the budget and the remote commands (every one under `timeout -k 30`), the release and the summary on
  an interrupt, the stop when the speed projection passes the limit, the watchdog;
- the cube channels (primary, secondary, control) and their path through the shipped `zscore_mean`;
- the pack's leakage audit (each kind of hit counted, a clean pack all zeros), the key hash of B's split, and the
  bound on the validation panel's place in B's split.

Runs on this branch before the report: the 22 tests above pass (none skipped); `test_repo_invariants.py` 7 passed;
`scripts/run_tests.sh fast` 1,034 passed, 11 skipped; `scripts/run_tests.sh full` 1,059 passed, 11 skipped.

## Risks

- **B's overconfidence on its own training molecules.** B trained on most real library molecules, so its score on
  them is sharper than on new molecules, and the residual sees a weak error signal there. The mitigations: the hard
  decoys mined under B, the GLACIER v1 groups (B did not train on them as spectra of these molecules), and checkpoint
  choice on molecules B never trained on.
- **The cube's view holds at most 3 spectra per molecule,** while training uses up to 8. The model sees fewer spectra
  in the read than in training.
- **The stack carries little of the ranker's gain** (Phase 0, (c)).

## Files outside git

None is kept: nothing on `main` and no open item of the queue reads them. The training pack was deleted with the
smoke run when the experiment was closed. Its files, as built (seed 20261202), for a check if it is ever built again:

| File (was this worktree's `build/track3_prepool_multispec/train_pack/`) | Bytes | SHA-256 |
|---|---:|---|
| `groups.parquet` | 5,316,716 | `d0ff09f066edfbfb947073f3b9355102e3a371196157cfb4e6012d44734642cc` |
| `spectra.parquet` | 11,549,973 | `634316ca973b83c9a49ec3d3a45a45ed2661ba51a0817e7a4d0a6e6f58fb0881` |
| `peaks_mz.npy` | 129,262,408 | `fc824a84d27eeb10a69cb0408e02491cf593380839d2ed088a84ca401db816ad` |
| `peaks_int.npy` | 129,262,408 | `4cb84bb644b98bcdb6d22f4d5fa165b55f2199ef89762b61f7156aee7977a355` |
| `structures.parquet` | 43,633,743 | `b0dd717e0d9441190891cae8862061651fb1e9ed2c92be2d659115be539aff65` |
| `fp_off.npy` | 19,380,224 | `d2ff33d5380ff8bdf425d46983840336dd07996099509543eddf2966e63f42c8` |
| `fp_idx.npy` | 223,703,742 | `a0d6f38c23d511a90ed9fa39dac60692dac444682ed3071ddc926858e47fc90d` |
| `fp_cnt.npy` | 223,703,742 | `2231f5eea9b7ec7ddd9758a7cb484ae4433b4ffdaac7fe98806868c9e4f0c1cb` |
| `pools.parquet` | 22,529,167 | `9ff782119ca4dddd506e8f7b28c79907da0067d33e2c633e5c94816d9d4ca4e4` |
| `manifest.json` | 3,669 | `299355c1d8c0b8d57ce1a7bd500733cd898001d54848d79eca39f2cab3c2be50` |

Built by `prepare_pack.py` in 255 seconds on 4 processes (`.venv/bin/python -I pipeline/results/track3_prepool_multispec/prepare_pack.py
--processes 4`). A GPU run would also read ranker B's checkpoint from the main checkout
(`build/isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt`, 404.9 MB, SHA-256
`6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030`) and, for the cube read, `build/dev04_cube`.

## Places where a document disagrees with the box

- The research report's 814k simulated set is not on this box; only GLACIER v1 (positive mode) and GLACIER v2's
  candidate caches are.
- The cube's development views keep at most 3 spectra per molecule; production and the placeholder test go up to 9.
- The ens4 checkpoints `ranker_v2_v2_A_best_ema.pt` and `ranker_v2_v2_B_best_ema.pt` have no `.record.json` beside
  them.
- The per-spectrum cosine caches that earlier records name are gone; Phase 0 recomputed them (parity 5.4e-7).
- B's preparation files (its ban list `banned_keys_ranker_v2_v2.txt`, its split and panel) are not on this box; the
  pack rebuilds a subset of B's bans to bound the validation panel's place in B's split.
- `pipeline/colab_client.py` prices an L4 at 2.33 compute units per hour; the brief uses 2.73. The plan uses 2.73.
- One Public natural products molecule of the cube has no candidate rows; Phase 0 skips it (`n_rows` 0).
