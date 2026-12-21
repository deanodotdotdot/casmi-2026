# #14a: self-supervised training of the ranker's spectrum encoder on unlabelled timsTOF spectra (exp-w5-timstof-ssl)

## Status

**Not kept: stopped by the user before the GPU run (3 December 2026, about 00:50 UTC). It used 0 compute units.** The
reason: the headroom reading forecast a gain far under the Track 3 gate, which does not justify three GPU sessions of
about 10.9 compute units. A ranker B that knew every answer would move `np_cho` through the locked stack by only
**+0.0170** (+0.0122 to +0.0223) when it puts the answer first by the smallest margin, and by **+0.0458** (+0.0367 to
+0.0552) when it puts it first by one within-molecule standard deviation; my forecast for the plan was `np_cho` about
**+0.001** (-0.003 to +0.004) with locked weights, against a gate of +0.020.

**No model was trained and no model was read, so nothing was measured about the idea itself.** The headroom reading
measures oracles, not this model. The pre-run review was cancelled, not passed.

What was done: Phase 0 (the data) is complete, and Phase 1 (the code, the packs, the tests and the CPU smoke runs) was
built and tested and was ready for the pre-run review at commit `8fd68d95`. The plan, the prediction and the decision
rule below were fixed before any read and were **not run**. To pick the work up again, see [To resume](#to-resume).

**Phase 0.** Of the four MassIVE sets of the queue, only MSV000090327 (*Piper* plant extracts on a timsTOF fleX, CC0) is
usable: MSV000087844 holds no timsTOF file, MSV000102724 is in Bruker's BAF format (no open reader), and MSV000098263 is
the ReFRAME drug library. 20 of its 46 runs (3.08 GB) give **228,167 unlabelled spectra** for training after DreaMS's
filters and duplicate cap and after 4 spectra that match evaluation spectra were left out.

**The headroom reading** ([phase1_headroom.json](phase1_headroom.json); 0 compute units; the judge's records are
`phase1_headroom_judge_*.json`, each read with `--no-log`; the control channel reads exactly 0). The new encoder would
enter the stack only as ranker B's column, one of the four columns of the ranker term, which is one of the four
channels of the locked combiner. Ranker B's own MRR@25 on `np_cho` is 0.344 against 1.0 for the oracles, so the stack
keeps only 0.026 to 0.07 of a gain of ranker B alone. To pass the gate, the new encoder would have had to raise ranker
B's own MRR@25 on `np_cho` by about 0.29 (from 0.344 to about 0.63), even at the most favourable rate. My forecast was a
gain of about +0.01 in ranker B's own score, which is about +0.001 through the stack
([Prediction](#prediction-written-before-any-read-not-run)).

## To resume

- **The code** ready for the pre-run review: commit `8fd68d95` on the branch `exp-w5-timstof-ssl` (pushed to `origin`).
  The commits after it change only this record.
- **A fresh pre-run review is still owed.** The review was cancelled, not passed: no reviewer has audited this code.
- **The inputs** (in this worktree's `build/track3_timstof_ssl/`, left as they are; [Files outside git](#files-outside-git)
  lists each with its size and SHA-256):
  - pack A, manifest SHA-256 `122c6f09e5fca9e099a65fc52d974fd868f5c0e9d8c02a3bc3fcbd0cb1eec65f`;
  - pack B, manifest SHA-256 `e0682c821f7b3fb68584f3e13a21885ec4951d8d9d00e24445c902b8c3991ed2`;
  - the unlabelled spectra, `unlabelled/spectra.parquet`, SHA-256
    `94505001beac009081c9532cac474a2c0d6df24851e9a7300492c48decb37726`;
  - DreaMS's SSL heads, `dreams/dreams_ssl_heads.pt`, SHA-256
    `eb06a3157fb6c8ca5cdd92906bf497f60849d2d0732c922cb71de72cd3efb45a`.
  If the worktree is removed, they are made again by `phase0_fetch.py` (hours, because MassIVE throttles), then
  `phase0_extract.py` (about 2 minutes) and `prepare_packs.py` (about 4 minutes); the heads by
  `timstof_ssl.export_heads` from DreaMS's `ssl_model.ckpt` (Zenodo record 10997887).
- **The three commands** (the coordinator only; the first two may run at once, the third after the first ends with a
  passing record):

  ```
  .venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage a -s tssl-a
  .venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage b --arm b0 -s tssl-b-b0
  .venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage b --arm ssl -s tssl-b-ssl
  ```

  Then, on the CPU: `.venv/bin/python -I pipeline/results/track3_timstof_ssl/eval_timstof_ssl_cube.py run`.
- **What would make it worth running:** a stack whose combiner gives the ranker channel more weight, or a refit of the
  spectral weights that ships with the change. With the combiner locked, the headroom reading above is the ceiling.

## Hypothesis

Ranker B's spectrum encoder (DreaMS, pre-trained by its authors on GeMS, mostly Orbitrap and Q-TOF spectra) has seen
few real timsTOF spectra of natural products: in the queue's shared training pack every labelled timsTOF spectrum
belongs to a molecule of an evaluation dataset, and those molecules are banned from training. Continuing DreaMS's own
self-supervised objective (masked-peak modelling and retention order) on unlabelled timsTOF spectra of plant extracts,
and then re-aligning the encoder to ranker B's frozen structure tower with the contrastive loss, may make the encoder's
vectors better on the timsTOF natural-product sets, where the ranker's order is weak (Enveda natural products, TIMS
Bench plant standards, and the CHO natural products of Public natural products).

## Graveyard rules that apply

- `hard-cho-real-only-finetune-01dec` ("do not fine-tune converged ranker/FLARE models on small real-only CHO subsets
  without preserving large-scale simulated COCONUT structural diversity"): Stage B trains on the whole shared pack
  (805,310 simulated molecules, one GLACIER v1 spectrum each, and every real spectrum that survives the bans) and on
  170,445 enveda-180 spectra, not on a CHO subset.
- `flare-cross-v2-02dec` ("... either freeze the pretrained backbone or match full 814k-sim ... scale, and enforce
  adduct->unknown dropout"): the full simulated set of the shared pack (the queue's stand-in for the 814k set) is used;
  Stage B replaces the adduct by the unknown row with probability 0.10 (ranker B was trained without it) and the energy
  with probability 0.50 (ranker B's own setting).
- `batch-ttt-frozen-struct-02dec` ("do not apply unsupervised LayerNorm/LoRA test-time adaptation to the Ranker spectrum
  tower alone while holding the FingerprintEncoder frozen"): Stage A is unsupervised training of the spectrum tower
  alone, but it is not test-time adaptation (no evaluation spectrum is used), it trains the whole encoder, and its
  checkpoint is never read alone: Stage B re-aligns it to the structure tower with the supervised contrastive loss, and
  the `b0` arm (Stage B without Stage A) isolates what Stage A adds.
- `regime-combiner-reweight-01dec` ("do not spend effort reweighting ... the existing 4 wave_d_s4 spectral channels"):
  the second reading refits the four spectral weights, as the coordinator asked, but only to compare "refit with the
  new ranker" against "refit with the shipped ranker"; a gain that the refit gives the shipped stack too is not
  counted.
- `prepool-multispec-ranker-02dec` (proposed by #17, not yet in the graveyard): "before any GPU run on one channel,
  read a label-using oracle of that channel through the judge's cube and stop when its interval's upper end is under
  the gate". That reading is [phase1_headroom.json](phase1_headroom.json) (see Status): the upper ends are 0.0223 (the
  smallest margin) and 0.0552 (one standard deviation), both above +0.020, so the rule does not stop the run by its
  letter. The gap between an oracle and a realistic model is the reason for my prediction.

## Phase 0: the data

### The four queue sets

The rulings come from [other_data.md](../../../other_data.md), section "MassIVE timsTOF natural-product datasets":
"Licences verified as CC0 1.0 for MSV000087844, 090327, 102724, 098263 ...". Each set's file list was read from the GNPS2
dataset cache (`https://datasetcache.gnps2.org/datasette/database.json`) with a generic client name, without
downloading any data file (`phase0_fetch.py list`, record [phase0_listing.json](phase0_listing.json)). Each set's
`params.xml` licence field reads CC0 (`default.license=on`).

| Set | other_data.md says | What the file list shows | Decision |
|---|---|---|---|
| MSV000087844 | the same *Piper* extracts on Orbitrap ID-X and timsTOF fleX (5.9 GB, 209,508 MS2) | 75 files, 6.36 GB: 19 Orbitrap `.raw` files, 28 `.mzML` files, all under folders named "LCMS data Orbitrap", and 4 `.mgf` exports. No Bruker `.d` folder and no timsTOF file. | **Dropped: not timsTOF.** The document disagrees with the set. |
| MSV000102724 | herbarium and garden plant extracts (54 GB, timsTOF Pro 2, positive mode only) | 141 Bruker `.d` runs, 58.4 GB, every one in the BAF format (`analysis.baf`), none in TDF | **Dropped: no open reader.** timsrust reads TDF and miniTDF, not BAF; only the vendor's library reads BAF, which the brief forbids. The set is also near the 60 GB limit alone. |
| MSV000090327 | *Piper* (21.7 GB) | 46 Bruker `.d` runs in TDF (23.3 GB in all; the spectrum files `analysis.tdf` and `analysis.tdf_bin` are 7.31 GB), positive mode | **Used.** The download takes only the two spectrum files of each run. |
| MSV000098263 | ReFRAME on timsTOF (48 GB) | 751 TDF runs, 51.5 GB | **Dropped: not natural products.** ReFRAME is a drug-repurposing library, and this set is the raw source of the train file's GNPS timsTOF spectra (GNPS timsTOF stress). |

The open reader is timsrust (Apache-2.0) through its Python binding `timsrust_pyo3` 0.4.1, installed with
`pip install --target` into `build/track3_timstof_ssl/pylib` (not into the shared `.venv`). The TDF SQLite file is
opened read-only (`mode=ro&immutable=1`).

### The download

`phase0_fetch.py fetch --dataset MSV000090327 --max-gb 8 --skip-prefix blank` took the two spectrum files of each run,
smallest runs first, into the new empty folder `build/track3_timstof_ssl/massive/MSV000090327/`, over HTTPS from
MassIVE's ProteoSAFe file service (`https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile?...`) with the client name
`generic-client/1.0`. MassIVE answered HTTP 429 (too many requests) often: the script backs off up to 300 s and gives up
on a file after 12 tries, and a loop restarted it after each give-up. **The download was stopped by hand after 20
complete runs** (3.08 GB; 41 files, 3,104,970,752 bytes with the 21st run's `analysis.tdf`, which is not used), because
20 runs already give 228,171 kept spectra, over the brief's aim of 200,000. The 20 runs are 18 *Piper* extracts and 2
pooled QC samples (`QC_RE1_1_1675.d`, `QC_RE1_1_1680.d`); the blank runs were skipped. Every file's URL, size and
SHA-256 is in [phase0_downloads.json](phase0_downloads.json) (SHA-256 of the record
`6ecdaa552f5240d8c2767eccd18e9e943204ab6b0ea0669915265d70dbf2dd04`).

### DreaMS's self-supervised checkpoint

Stage A continues DreaMS's own objective, so it needs DreaMS's two self-supervised heads (the masked-peak classifier and
the retention-order head). `ssl_model.ckpt` was not on this box, although `data/dreams/SOURCE.md` names it. It was
downloaded from `https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1` (DreaMS, MIT licence) into
`build/track3_timstof_ssl/dreams/`: 1,392,710,212 bytes, SHA-256
`4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef`. It is read with torch's weights-only unpickler and
inert stand-ins for its argument classes (never a full unpickle). Its two heads were written to `dreams_ssl_heads.pt`
(82,011,122 bytes, SHA-256 `eb06a3157fb6c8ca5cdd92906bf497f60849d2d0732c922cb71de72cd3efb45a`), so that the GPU
session uploads 82 MB instead of 1.39 GB. The heads file records the SHA-256 of the checkpoint it came from, and the
trainer refuses a heads file whose source is not that checkpoint.

### The extraction

`phase0_extract.py --processes 2` (record [phase0_extract.json](phase0_extract.json)). Every step of DreaMS's own
preparation of its GeMS-A10 set, in order, on the 20 runs:

| Step | Spectra |
|---|---:|
| MS2 spectra read (one per precursor, its PASEF frames summed and centroided by timsrust) | 487,957 |
| After the repository's peak cleaning and DreaMS's quality checks (charge 1 or unknown, precursor at most 1,000, 3 to 128 peaks, intensity ratio at least 20, at least 3 peaks above 10% of the base peak) | 244,137 |
| After DreaMS's duplicate cap (at most 10 spectra per LSH cluster; 196,067 clusters) | **228,171** |
| Left out because they match a spectrum of an evaluation dataset or a competition file (below) | 4 |
| For training (pack A) | **228,167** |

The checks that removed the most: the intensity ratio under 20 (149,746), the peak count outside 3 to 128 (31,077),
fewer than 3 peaks above 10% (29,813) and a charge other than 1 (28,247). Every spectrum is positive mode and at 20 eV
(the runs' only setting). 19,344 kept spectra have an unknown charge (timsTOF found no isotope pattern; their precursor
is the largest peak's m/z).

**The overlap audit.** A kept spectrum "matches" a reference spectrum when its precursor is within 10 ppm and the binned
cosine (0.02 Da, square-root intensities) is at least 0.90. References: the competition train file's Enveda examples
(1,182 spectra) and GNPS timsTOF rows (22,763), the competition test file on this box (1,213), and the four development
datasets' own queries (their widest view, up to 16 spectra per molecule: Enveda natural products 800, TIMS Bench plant
standards 73, Public natural products 24,709, GNPS timsTOF stress 21,217). Kept spectra involved: 2 against the train
file's Enveda examples, 2 against the Enveda natural products queries, 1 against the train file's GNPS timsTOF rows and 1
against the GNPS timsTOF stress queries; none against TIMS Bench, Public natural products or the test file. Together
these are 4 different kept spectra; they are flagged `excluded_overlap` and left out of training. A self-check finds 500 of 500
kept spectra against themselves.

**Comparison with the timsTOF spectra this repository already has** (medians, with the 5% and 95% points):

| Spectra | Count | Precursor m/z | Peaks | Polarity |
|---|---:|---|---|---|
| These unlabelled spectra (kept) | 228,171 | 328 (122 to 701) | 33 (mean 39) | positive only, 20 eV |
| Enveda natural products (the train file's Enveda examples) | 1,182 | 387 (198 to 854) | 70 (mean 110) | 794 positive, 388 negative |
| enveda-180 (a sample of 20,000 of the 1,137,312) | 20,000 | 347 (275 to 741) | 38 (mean 59) | 77% positive |
| GNPS timsTOF (the train file's) | 22,763 | 412 (270 to 576) | 37 (mean 48) | positive only |

The unlabelled spectra are lighter and have fewer peaks than the Enveda natural products, which are the closest public
set to the hidden test.

### What these spectra add

- **Natural products on timsTOF without a label.** The cleaned table's timsTOF spectra are enveda-180 (1,137,312
  spectra of the Enamine screening library, synthetic drug-like molecules), the GNPS timsTOF spectra (22,763, mostly the
  ReFRAME drug-repurposing library) and the Enveda examples (1,182, an evaluation dataset). These 228,167 spectra are
  plant extracts (*Piper*), the chemistry of the test, on a timsTOF fleX. They are the only timsTOF natural-product
  spectra on this box that belong to no evaluation molecule.
- **What they lack.** No structure, so they can enter only self-supervised training (Stage A). Positive mode only, one
  energy (20 eV), unknown adducts, fewer peaks (median 33 against Enveda's 70) and a lower precursor mass (median 328
  against 387). 20 runs of one plant genus: the chemistry is narrow.
- **How they compare in size.** Ranker B already trained on enveda-180 timsTOF spectra (capped at 30% of each epoch's
  molecules). These spectra add about 0.2 million timsTOF spectra to DreaMS's pre-training set of tens of millions
  (GeMS), so Stage A is a short continuation, not a new pre-training.

## Phase 1: the plan (built and tested on the CPU; not run)

### The model and the two stages

The start is ranker B as shipped (`ranker_v2_v2_B_best_ema.pt`, SHA-256 `6aa0d7ef2b46...`): a DreaMS spectrum encoder
(7 layers, 95.6 million parameters) with additive adduct and energy conditions, and a fingerprint structure tower. It is
switched from the legacy attention mask (which masks padded queries) to the key mask (which masks padded keys), as
AGENTS.md's gate 3 asks, through a checkpoint flag: a legacy checkpoint loads and scores as before (tested). The
temperature stays at ranker B's value (0.010118) and is not learned.

- **Stage A** (DreaMS's self-supervised objective). Each batch of 256 spectra holds 77 pairs of unlabelled spectra from
  the same run (154 spectra) and 102 replayed real spectra of the training molecules (all instruments, both
  polarities). The loss is DreaMS's: the masked-peak loss (30% of the peaks, at least 2, chosen in proportion to
  intensity; the m/z of a masked peak set to -1; 20,000 classes of 0.05 Da; focal loss with gamma 5) on every spectrum,
  and with weight 0.2 the retention-order loss on the pairs. DreaMS's random m/z shift (probability 0.2, up to 50) is
  kept. For the first 300 steps only the two heads train. The adduct of an unlabelled spectrum is unknown; its energy is
  20 eV. Stage A trains the whole encoder, the adduct and energy tables and the heads.
- **Stage B** (the contrastive re-alignment). InfoNCE at ranker B's temperature against ranker B's frozen structure
  tower. Each item's candidates are its answer, up to 24 same-formula decoys of the shared pack, and the other answers
  of the batch (a candidate with the answer's own structure is masked). The structure tower runs once, at the start of
  the job, over every structure of the pack, and its vectors stay on the GPU (no frozen model in the training loop).
  Adduct to unknown with probability 0.10 (the graveyard's rule; ranker B used none), energy to unknown with
  probability 0.50 (ranker B's own). Stage B trains the encoder and the
  condition tables.
- **Two arms of Stage B**, each in its own session: `ssl` starts from Stage A's best checkpoint; `b0` starts from ranker
  B. Both use the same pack, seed and settings, so `ssl - b0` is what Stage A adds.

Learning rates (peak; linear warm-up, then cosine to 0.1 of the peak; AdamW without weight decay; gradient clip 1.0;
EMA 0.999):

| | Stage A | Stage B |
|---|---:|---:|
| Encoder | 3e-5 | 1.41421e-5 (ranker B's own) |
| Peak MLP and final norm (`small_mult`: 10 in Stage A, 30 in Stage B) | 3e-4 | 4.24263e-4 |
| Adduct and energy tables | 1e-4 | 1e-4 |
| SSL heads | 1e-4 | (none) |
| Steps, warm-up | 4,500, 500 (300 heads only) | 4,500, 300 |
| Validation | every 900 steps | every 900 steps |

The peak MLP and the final norm get a higher rate than the rest of the encoder: their weights are large for their size,
so they move about 20 times less than a layer per step at the same rate (a smoke run at a high rate moved them 0.17% and
0.09% a step against several percent for a layer). The learning-rate probe (below) set the multiplier: 10 in Stage A,
30 in Stage B.

**The learning-rate probe** (`train_timstof_ssl.py probe`, CPU, the real ranker B, the trial packs; records
[lr_probe_stage_a.json](lr_probe_stage_a.json), [lr_probe_stage_b.json](lr_probe_stage_b.json) and
[lr_probe_stage_b_small_mult_10.json](lr_probe_stage_b_small_mult_10.json)). Each probe runs 24 steps at the peak rates
(batch 64) and reads each group's movement after 6, 12 and 24 steps. The growth from 12 to 24 steps gives an exponent
(0.5 is a random walk, 1 a steady direction; the probes read 0.37 to 0.69 for the encoder and the tables). The trial
packs were built from the first 5 runs and before enveda-180 was added to pack B; the probe reads how far the weights
move per step, which the larger packs should not change much. The movement of the saved
EMA at the end of the 4,500 planned steps is projected from the probe and the schedule (warm-up, cosine, the frozen
head warm-up, the EMA's lag) three ways: linear (the highest), with the fitted exponent, and as a random walk (the
lowest). The 1% gate needs the lower projections to pass:

| Stage, multiplier of the small groups | Lowest group, fitted exponent | Lowest group, random walk | All groups at 1% or more |
|---|---|---|---|
| A, 10 | 3.3% (Fourier extension) | 2.0% (final norm) | yes |
| B, 10 | **0.61% (final norm)**; peak MLP 0.86% | **0.60% (final norm)** | **no** |
| B, 30 (the plan) | 1.44% (Fourier extension) | 1.79% (final norm) | yes |

So Stage B runs the peak MLP and the final norm at 30 times the encoder's rate (4.24e-4). The encoder's layers project
at 2.2% to 2.5% (fitted) in Stage B and 5.9% to 7.0% in Stage A. The probe's batch is 64, not 256: a larger batch has
less gradient noise, and the movement should be closer to the linear projection, not lower.

### The packs and the leakage audit

`prepare_packs.py --processes 2` (record [leakage_audit.json](leakage_audit.json); `ok: true`). Both packs are in
this worktree's `build/track3_timstof_ssl/`; each has a `manifest.json` that lists every file's size and SHA-256.

- **Pack A** (Stage A; manifest SHA-256 `122c6f09e5fca9e099a65fc52d974fd868f5c0e9d8c02a3bc3fcbd0cb1eec65f`, 216,574,186
  bytes): 204,723 unlabelled spectra for training and 23,444 for validation (2 whole runs held out by a hash of the run
  name, `QC_RE1_1_1680.d` and `piper_26_RE7_1_1678.d`, so that retention-order pairs stay within a run); the replay:
  566,150 real spectra of the training molecules (170,445 of them enveda-180) and 2,000 held out.
- **Pack B** (Stage B; manifest SHA-256 `e0682c821f7b3fb68584f3e13a21885ec4951d8d9d00e24445c902b8c3991ed2`,
  1,131,680,201 bytes): 1,373,460 items: 397,705 real spectra of the shared pack's 89,001 trainable real molecules,
  805,310 GLACIER v1 simulated spectra (one per simulated molecule, its energy drawn among 20, 35 and 60 eV), and
  170,445 enveda-180 spectra (one per molecule; they make 30% of the real items, as in ranker B's own training, because
  the shared pack has no real timsTOF spectrum left once the development answers are banned). 284,130 items are CHO and
  149,840 negative mode. Isomer pools: up to 24 same-formula decoys (mean 17.3); 12,889 items have none and train on the
  batch's other answers only. 3,172,611 structures with their Morgan count fingerprints (none failed).
- **The internal panel** (Stage B's checkpoint choice; the same in both arms): 962 real molecules of the shared pack
  (4,327 spectra; 131 CHO; none timsTOF) whose keys ranker B never trained on. They are the first 2,800 keys of ranker
  B's own validation order after this pack's bans; the bound on their place in ranker B's order is 2,895, inside ranker
  B's 3,000 validation molecules. Candidates: the answer and up to 24 same-formula structures of the shared pack's
  validation split (mean 23.4).

**The leakage audit** (each count must be 0): banned blocks in training items, in training structures and in panel
candidates; development answers (all folds, both keys) in training structures and in panel candidates; held-out
(`final_slice_t1`) blocks in any structure; panel blocks in training items, training pools and the replay; held-out
blocks in training items; panel molecules outside ranker B's unseen keys; matched unlabelled spectra in pack A; CASMI
files read. All are 0. The bans (both keys of every molecule): 16,544 blocks, from the shared pack's list (the frozen
exclusion lists, `final_slice_t1` with its aliases, the identity registry's CASMI, Enveda and TIMS Bench members, the
cube's answers), `build_banned_key_set` again (its check that the bans cover the held-out list passes: 7,216 of 7,216),
and every answer of the four development datasets in every fold (12,655 keys). This is stricter than the shared pack,
which trains on 8,357 development answers outside the cube; here none is trained on.

### The health gates (AGENTS.md's six model-health gates)

Every validation computes the gates on the EMA's weights, and every saved checkpoint has a `.record.json` with:

1. the relative L2 movement of every module group from its start and from ranker B (`||W - W_start|| / ||W_start||`);
   a group meant to adapt that moved under 1% fails the run; the step count of the checkpoint is recorded (a checkpoint
   at step 0 or from before the run's start fails);
2. every learnable scalar and its clamp headroom (none may finish within 5% of a bound; ranker B's temperature is fixed
   and recorded); the norm of the adduct and energy tables and of each table's unknown row (a norm of 0 fails;
   ranker B's unknown-adduct row starts at norm 0 and is trained by Stage A's unlabelled spectra and by Stage B's 0.10
   dropout; a test checks its gradient);
3. the key mask (a checkpoint flag; tested: padding does not change the vector under the key mask and does under the
   legacy mask);
4. the score scales: the evaluation writes the per-molecule spread of each ranker column and the new column's ratio to
   ranker B's; the shipped `zscore_mean` puts every column on its per-molecule z-score before the mean;
5. no fitted weight in Stage A or Stage B (the refit reading keeps every weight >= 0);
6. the tensors themselves: each record names its file's SHA-256, and the pre-merge reviewer reads the `.pt` files.

The trainer exits 2 when no validated EMA passes the gates or when the last one does not; the launcher then raises,
and the evaluation refuses a checkpoint whose record fails. The primary checkpoint is the best EMA among the
validations that passed the gates (Stage A: the lowest held-out masked-peak loss; Stage B: the highest panel MRR). The
last EMA is saved too. A run refuses an output folder that already holds a checkpoint, a status or a log (no silent
restart and no resume).

### The GPU plan (not run)

Three Colab sessions, each on one L4 and each under 2 hours (the launcher's hard limit; the watchdog stops the work at
the limit less a 300 s release reserve). There is no fallback GPU: the trainer runs in bfloat16 and refuses a GPU
without native bfloat16, which rules out the T4. Both stages do not fit one session: Stage A needs about 74 minutes and
Stage B about 83.

| Session | What | Starts | Upload | Expected | Worst case |
|---|---|---|---:|---|---|
| `tssl-a` | Stage A | at once | 738 MB | 74 min, 3.37 CU | 2 h, 5.46 CU |
| `tssl-b-b0` | Stage B, arm `b0` (from ranker B) | at once, beside `tssl-a` | 1,571 MB | 83 min, 3.76 CU | 2 h, 5.46 CU |
| `tssl-b-ssl` | Stage B, arm `ssl` (from Stage A's best EMA) | after `tssl-a` ends and its record passes | 1,571 MB | 83 min, 3.76 CU | 2 h, 5.46 CU |

In all: about 10.9 compute units expected and 16.4 at most; about 2 h 50 min of wall-clock time with two sessions at
once (the swarm's cap). The rate is 2.73 compute units an hour for an L4 (the brief's; `pipeline/colab_client.py` says
2.33). Each session downloads at most the best and the last EMA checkpoints with their records, the status and the log
(845 MB), each file only when its worst-case transfer fits before the deadline.

Each session: the launcher checks the inputs on this box first (the pack's manifest SHA-256 against the leakage audit's,
the audit `ok`, ranker B's SHA-256, for `ssl` a healthy Stage A record whose SHA-256 matches its checkpoint); opens the
session with an explicit name and its own `--config` file; uploads; checks bfloat16 on the VM; starts the trainer under
`timeout -k 30 3300` with `--max-train-seconds 3000`; reads the trainer's speed projection after its first 100 timed
steps (`SPEED_PROJECTION`: seconds per step, the projected end time and compute units) and kills the job when the
session would pass its limit; polls the job with a timeout on every remote command; downloads; and releases the VM
(`colab stop`) on every exit path, SIGTERM, SIGINT and SIGHUP included. The trainer shortens the run to the steps that
fit its time (when at least 60% of the plan fits; the cosine schedule is recomputed) or stops with exit code 3. Its
output goes to a file, not a pipe.

The exact commands (never run; the coordinator would run them; the second waits for nothing, the third waits for the first):

```
.venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage a -s tssl-a
.venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage b --arm b0 -s tssl-b-b0
.venv/bin/python -I pipeline/results/track3_timstof_ssl/colab_timstof_ssl.py --mode train --stage b --arm ssl -s tssl-b-ssl
```

Each writes to its own folder in this worktree's `build/track3_timstof_ssl/` (`colab_a`, `colab_b_b0`, `colab_b_ssl`)
with its `--config` file there (`colab/sessions_<name>.json`), and refuses a folder that already holds a checkpoint (the
trainer on the VM also refuses an output folder with a checkpoint, a status or a log: no resume). `--mode
plan` prints the same plan without calling `colab`. The remote command of each session:

```
stage_a  --steps 4500 --batch 256 --lr-enc 3e-05 --lr-tables 0.0001 --warmup 500 --val-every 900 --seed 1403 --small-mult 10.0 --lr-heads 0.0001
stage_b  --steps 4500 --batch 256 --lr-enc 1.41421e-05 --lr-tables 0.0001 --warmup 300 --val-every 900 --seed 1403 --small-mult 30.0 --arm b0|ssl
```

Then, on this box (CPU, 0 compute units): `eval_timstof_ssl_cube.py run` (both readings; it refuses a checkpoint whose
record fails).

### Evaluation

The evaluation script is [eval_timstof_ssl_cube.py](eval_timstof_ssl_cube.py) (CPU only, after the GPU runs). Stage
B's checkpoint takes ranker B's place in the shipped four-checkpoint ranker term: the cube's column `cos_B_ema` changes
by the new checkpoint's cosine minus ranker B's cosine, both computed with the shipped function
(`contrastive.cosines_of_several`: the cube's spectra view, at most 3 spectra per molecule, the `formate_equal` adduct
weights) on every development molecule (folds 0 to 4). Ranker B through this path matches the cube's column within
float32 rounding, not bit for bit (at most 4.8e-7 on Enveda natural products and TIMS Bench plant standards:
`eval_timstof_ssl_cube.py parity`); the difference cancels that rounding, so the control channel (ranker B itself) is
the cube's column bit for bit. The other three columns, the combiner and the priors stay frozen.

## Prediction (written before any read; not run)

Written on 3 December 2026, before any GPU run and before any read of a new model. Paired differences on folds 0 to 4,
references hidden (`noref`), against the frozen `wave_d_s4_t1a`:

| Reading | My central value | My range |
|---|---:|---|
| Primary (locked weights), `np_cho` | +0.001 | -0.003 to +0.004 |
| Primary, `np_0_4` | +0.001 | -0.003 to +0.003 |
| Primary, `np_chno` | 0.000 | -0.004 to +0.003 |
| Primary, `enveda_0_4` | 0.000 | -0.006 to +0.006 |
| Primary, `timsbench` (17 molecules; one molecule moves it by up to 0.06) | 0.000 | -0.03 to +0.03 |
| Primary, `dev_pubchem_only` | +0.001 | -0.003 to +0.004 |
| Second reading (refit with the new ranker against refit with the shipped one), `np_cho` | +0.001 | -0.003 to +0.006 |
| Attribution (`ssl` against `b0`), `np_cho` | 0.000 | -0.003 to +0.003 |
| Ranker B's own MRR@25 on `np_cho` (reported, not a gate): `ssl` minus ranker B | +0.01 | -0.02 to +0.03 |

**The chance that the primary reading passes the Track 3 gate (+0.020 on `np_cho`): under 2%.** The reasons:

- The headroom reading (Status): even a ranker B that knows every answer moves `np_cho` by at most +0.046 through the
  locked stack, and by +0.017 when it puts the answer first by the smallest margin.
- A realistic change of the encoder moves ranker B's own score by a few hundredths at most. Ranker B already saw
  large amounts of timsTOF data in its own training (the enveda-180 library, 1,137,312 timsTOF spectra of 182,941
  molecules in the cleaned table, capped at 30% of each epoch's molecules: `pipeline/results/ranker_v2/ranker/train.py`,
  `synthetic_cap`), so the domain gap that the hypothesis names is smaller than the shared pack suggests. The unlabelled spectra add plant extracts at one energy (20 eV) and positive mode only, with fewer peaks
  than the evaluation spectra (Phase 0).
- Stage B alone (`b0`) continues a converged ranker on a pack that is close to its own training data, so I expect it
  to read near 0 too, and `ssl - b0` near 0.

The coordinator's prediction in the queue was +0.000 to +0.004 with locked weights and up to +0.008 with the spectral
weights refit. Mine is a little lower for the refit, because ranker B is one of the four columns of the ranker term and
the refit can raise only the weight of the whole term.

## Decision rule (fixed before any read; not run)

Fixed before any read; the same text is in `eval_timstof_ssl_cube.py` (`DECISION`, `ATTRIBUTION`, `REFIT`), and the
script applies it.

**The primary reading (locked weights).** The checkpoint is `stage_b_ssl_best_ema.pt` (the best EMA on the internal
panel among the validations that passed the health gates); no other checkpoint of the `ssl` arm is read on the cube.
It replaces ranker B's column as described in [Evaluation](#evaluation). `judge.py cube --tier dev04 --baseline
wave_d_s4_t1a --preset wave_d_s4_t1a --modes noref,twins,nolib --track track3`. The Track 3 gate passes only when all of
these hold:

1. the judge's verdict is `KEEP`;
2. `np_cho` (noref) gains at least +0.020, and the lower end of its 95% interval is above 0;
3. `np_chno` (noref) is at least -0.005;
4. `enveda_0_4` (noref) is at least 0.000 (no fall);
5. `timsbench` (noref) is at least 0.000 (no fall);
6. the control channel (ranker B through the same path) reads exactly 0.000 on every slice that is read;
7. the primary checkpoint's `.record.json` passes the health gates, and so does its Stage A start's record.

A slice that a check reads and the report lacks fails that check.

**The second reading (the spectral weights refit out of fold; #17's protocol, unchanged).** The four spectral weights of
`combiner_v2` (ranker, GLACIER, FLARE v1, FLARE v2) are refit 5 times out of fold on folds 0 to 4 (each fold applies the
fit on the other four; every weight >= 0 through a softmax; the spectral variance locked to the frozen stack's, 0%
shrinkage; the priors, the formula term, the fragment, loss and analogue terms, the library rule and ICEBERG's backfill
frozen; NP-balanced molecule weights 0.65 / 0.35, as `combiner_v2` was fitted). "Refit with the new ranker" is read
against "refit with the shipped ranker", so a gain that the refit gives the shipped stack too is not counted. The same
thresholds as the primary reading, in noref. The refit with the control channel must equal the refit with the shipped
ranker for every molecule, bit for bit. Also reported: each refit arm against the frozen `wave_d_s4_t1a`.

**Attribution.** `ssl` against `b0` with the judge's paired comparison (tier dev04). Stage A is credited only when the
primary passes and `ssl - b0` on `np_cho` (noref) is above 0 with its 95% interval above 0. When the primary passes and
that interval includes 0, the gain comes from Stage B alone (the key mask, the condition dropout, the re-alignment),
`b0` is the simpler candidate, and the coordinator decides.

**Reported with paired differences and 95% intervals:** `np_cho`, `np_0_4`, `enveda_0_4`, `timsbench`, `np_chno`,
`np_both_polarities` and `dev_pubchem_only`, in the three modes, for the primary reading, the second reading, `b0` and
the attribution; and each checkpoint's own MRR@25 per slice (a report, not a gate).

**The outcome.** The primary reading decides `KEEP` or not. The second reading is reported beside it and does not
change the verdict by itself: a pass on the refit alone goes to the coordinator, because a kept change would then need
the refit weights to ship (a change of the combiner, outside this experiment).

**What no reading may use.** The held-out list (`final_slice_t1`) and every banned key stay out of training, out of the
checkpoint choice and out of the panel (leakage audit). The choice of the best checkpoint reads only the internal panel,
whose molecules are no evaluation molecule. No CASMI file is read; the external check is read once, after a pre-merge
`PASS`, only if the change is kept.

## Where the documents disagree with this box

- [other_data.md](../../../other_data.md) describes MSV000087844 as "the same *Piper* extracts on Orbitrap ID-X and
  timsTOF fleX" and says to "use MSV000087844 as paired positives". The set holds only Orbitrap files (`.raw`, `.mzML`,
  `.mgf`). The timsTOF half of the same study is probably MSV000090327 (its runs are in a folder named "20220915 MZmine
  Paper Piper"); pairing the two would need the sample names matched across sets.
- other_data.md describes MSV000102724 as timsTOF Pro 2 data of 54 GB. All 141 runs are in Bruker's BAF format, which
  no open reader reads, and the listing gives 58.4 GB.
- other_data.md lists MSV000098263 among the "timsTOF natural-product datasets". It is ReFRAME, a drug-repurposing
  library, and the raw source of the train file's GNPS timsTOF spectra.
- other_data.md gives MSV000090327 as 21.7 GB; the listing gives 23.3 GB (7.31 GB of spectrum files).
- `data/dreams/SOURCE.md` names DreaMS's `ssl_model.ckpt`, but the file was not on this box; it was downloaded from
  Zenodo (above).
- `pipeline/colab_client.py` prices an L4 at 2.33 compute units an hour; the brief and #17's measurement say 2.73. The
  plan uses 2.73.
- `pipeline/docs/graveyard.jsonl` has an empty line (line 23); a strict JSON-lines reader fails on it.
- Ranker B through the shipped cosine function does not reproduce the dev04 cube's `cos_B_ema` bit for bit (at most
  4.8e-7 apart on Enveda natural products and TIMS Bench plant standards). Any experiment that writes a recomputed
  ranker column into the cube should add its change to the cube's value, as this one does, or its control will not read
  exactly 0.

## Files outside git

None of them is read by `main`. The GPU runs read the packs, the heads file and ranker B; the evaluation reads the cube
and ranker B from the main checkout's `build/`. All are in this worktree's `build/track3_timstof_ssl/`:

| Path | Bytes | SHA-256 | Made by |
|---|---:|---|---|
| `pack_a/` (6 files; each file's size and SHA-256 in its `manifest.json`) | 216,574,186 | manifest `122c6f09e5fca9e099a65fc52d974fd868f5c0e9d8c02a3bc3fcbd0cb1eec65f` | `prepare_packs.py` (about 4 minutes) |
| `pack_b/` (11 files; the same) | 1,131,680,201 | manifest `e0682c821f7b3fb68584f3e13a21885ec4951d8d9d00e24445c902b8c3991ed2` | `prepare_packs.py` |
| `unlabelled/spectra.parquet` | 99,884,557 | `94505001beac009081c9532cac474a2c0d6df24851e9a7300492c48decb37726` | `phase0_extract.py` (about 2 minutes) |
| `unlabelled/manifest.json` | 9,586 | `3112e3c7aa8dd5cbef137b4e097d7dbc2326eacd9396ad1c149aac01549a9a89` | `phase0_extract.py` |
| `massive/MSV000090327/` (41 files; each in `phase0_downloads.json`) | 3,104,970,752 | per file in the record | `phase0_fetch.py` (hours, because of MassIVE's throttling) |
| `dreams/ssl_model.ckpt` | 1,392,710,212 | `4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef` | Zenodo record 10997887 |
| `dreams/dreams_ssl_heads.pt` | 82,011,122 | `eb06a3157fb6c8ca5cdd92906bf497f60849d2d0732c922cb71de72cd3efb45a` | `timstof_ssl.export_heads` |
| `pylib/` (`timsrust_pyo3` 0.4.1, Apache-2.0) | 7,126,439 | | `pip install --target` |

Inputs from the main checkout's `build/` (read-only): ranker B
(`isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt`, SHA-256 `6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030`),
the shared Track 3 pack (`track3_train_pack_glacier_v1/train_pack/`, each file checked against its `INSTALLED.json`),
the cleaned table (`clean/combined.parquet`), the evaluation datasets and the dev04 cube.

## Files

- `phase0_fetch.py`: the listing and the download (anonymous, generic client name).
- `phase0_extract.py`: the extraction of MS2 spectra from the TDF runs, DreaMS's checks, the duplicate cap, the
  comparison and the overlap audit.
- `prepare_packs.py`: the training packs (pack A: unlabelled spectra and replay; pack B: the contrastive pack from the
  shared Track 3 pack and enveda-180) and the leakage audit.
- `train_timstof_ssl.py`: the trainer (Stage A, Stage B, the learning-rate probe).
- `colab_timstof_ssl.py`: the Colab launcher (plan mode never calls `colab`; only the coordinator runs train mode).
- `eval_timstof_ssl_cube.py`: the evaluation on the dev04 cube (both readings).
- `phase1_headroom.py`: the oracle readings of ranker B's channel through the locked stack.
- `pipeline/isomer_rank/timstof_ssl.py`: the model code (the SSL heads, the masking, the losses, the health gates).
- `pipeline/tests/test_timstof_ssl.py`: the tests.
