# F2-DiffCross-v2: pre-GPU engineering record (Stage 1B, Track A v2)

**Verdict: INFRA.** The code, the scaled training pack, the CPU smoke runs and the Colab launcher are ready for a
read-only pre-GPU review. No GPU was allocated (0.0 compute units). No effectiveness claim is made: the smoke
readings below test the infrastructure only. No rank-cutoff statistic is computed anywhere.

## What changed from v1 (`pipeline/orth_diffcross`)

1. **Atom-level model** (`pipeline/orth_diffcross_v2/model.py`, 32.9M parameters at the default size). A stereo-free
   atom Graph Transformer (2 GINE layers, then 4 Graphormer layers with a shortest-path bias over 0..10 and an edge
   bias) keeps one token per heavy atom. Each atom token gets the slate's WL difference tags before it sees the
   spectrum: uniqueness `u` at radius 1, 2 and 3, `is_diff = u2 > 0.5`, and the hop distance to a differing atom
   (0..8, divided by 8). Two atom-to-peak cross-attention layers (with a sink), a peak-to-atom MaxSim summary, four
   readouts (mean, max, diff-gated, MaxSim) contrasted across the slate, and v1's bond-cut fragment alignment
   (M, U, M*w, U*w) feed a 3-layer comparative transformer with no candidate positions. Output is `z / tau`, with
   `tau` in [0.05, 5.0].
2. **Spectrum tower.** The M2 subformula tokenizer (`pipeline/subformula_ranker/tokenizer.py`, run on the fly in
   the collate function, 0.011 s for a full 48-slate + 16-pair batch) feeds a 6-layer, d=384 encoder with a pairwise
   neutral-loss bias and Fourier m/z and neutral-loss channels. Conditioning: adduct (10 + unknown), polarity, CE
   kind, CE value with an unknown embedding, and precursor m/z, initialised at std 0.05. 10% of training rows drop
   each field to unknown. `use_instrument_token=False` is enforced in the config (graveyard #66).
3. **Blind twin.** One stacked pass scores the real batch and the same batch with every peak removed. Inference
   uses `z = real - blind`, zero-meaned over the slate and set to exactly 0 when a spectrum has no peaks. Loss:
   slate cross-entropy + pair cross-entropy + 0.5 x twin-swap hinge + KL(uniform || softmax(blind)) + 0.1 x
   mean(blind^2).
4. **Scaled pack** (`pack_builder.py`, record in `pack_manifest.json`). See below.
5. **Scorer** (`score_s_sel.py`). Candidates become nodes, one per stereo-free canonical SMILES, sorted. A Morgan-2048
   Tanimoto matrix gives local slates of 8 along a nearest-neighbour path (stride 4, so consecutive windows share 4)
   plus medoid bridge slates. The code asserts that the slates form one connected component. Per spectrum, an exact
   least-squares potential (sparse Laplacian solve) gives each node's score. The row score is the mean over up to 3
   spectra (the sum and a Plackett-Luce potential are diagnostics). P2 uses one shared candidate context per
   (dataset, formula), so a candidate-only score gives T = 0 exactly (unit test).

## Scaled pack (`build/orth_diffcross_v2/pack_diffcross_v2.tar.gz`)

| Item | Value |
| --- | --- |
| Archive | 188,560,404 bytes (179.8 MiB), SHA-256 `e63068c6448731763aef8b47ff1f741298250ec2ceb2671d0a2aae4e014b6fa8` |
| Molecules | 288,177 (train 281,576, val 6,601); 222,901 with real spectra (216,913 in train), 64,117 hard negatives |
| Real-spectrum molecules as answer / rival / both | 183,085 / 207,776 / 170,316 |
| Slates | train 436,803 (from 180,428 answers), val 4,112 (2,657 answers); K = 4..8 |
| Spectra | 583,800 measured (404,670 enveda-180); zero simulated spectra read |
| Measured close-isomer pairs (S0-2) | 29,160 unbanned group pairs, 20,134 with CE-matched spectra; 73,571 spectrum pairs (train 49,021 / 12,660 molecule pairs; val 24,550 / 7,474) |
| Ban union | 15,953 keys (15,330 canonical + 623 plain ik14); `collect_banned_keys(include_dev04=False)` only |
| Overlap counts (all asserted 0) | molecule, ik14, pair component, scaffold, formula (train vs val); full key and ik14 vs ban |
| Locked paths opened | 0 (21 guarded reads, each with size and SHA-256) |
| Build | 309 s, peak RSS 7.5 GiB (main process) |

**Split.** The split comes before any sampling. Union-find joins molecules that share a pair edge, a neutral-form
formula or a Murcko scaffold. The giant component (87.9% of 256,619 positives) goes to train. Other components fill
val, in sha256 order, up to 8%. Hard negatives inherit their formula's split. A hard negative is dropped when its
scaffold occurs in the other split (61,134 dropped). Because the giant component goes to train, the small pair
components fall mostly into val, so 37% of molecule pairs are in val.

**Slates.** Slates are drawn pivot first. A real-spectrum pivot, never itself a member, picks the hardest Morgan
Tanimoto tier (0.50, 0.35, 0.20, then any same-formula isomer) at which it has at least 4 real neighbours. Hard
negatives fill in at that tier only when real neighbours are too few (train only). The members are a uniform subset of
the pivot's neighbours, and the answer is uniform among the real members. The tier depends on the pivot alone, so the
members are exchangeable. Train tier shares: 0.50: 2.5%, 0.35: 6.7%, 0.20: 63.8%, any: 27.0%; 15.8% of train slates
use hard negatives. Validation slates use real rivals only.

Two earlier designs failed the build's own blind audit and were discarded. (a) v1's rule (answer neighbours at
Tanimoto >= 0.5) kept only 14,275 answers. (b) An answer-first tier ladder let the answer's isolation choose the tier,
which gave a mean-Tanimoto AUC of 0.417. Hard negatives in the small validation pools pushed the val u_a AUC to 0.468,
hence real-only validation slates.

**Blind slate audit** (2,000 slates per split; band 0.47-0.53):

| Feature | train AUC | val AUC |
| --- | --- | --- |
| mean Tanimoto to slate | 0.519 | 0.503 |
| min WL diff-atom fraction | 0.482 | 0.505 |
| u_a unique-atom fraction | 0.489 | 0.500 |
| is_train_mol (descriptive) | 0.567 | 0.500 |

On train, `is_train_mol` equals `has_measured_spectrum`, since every W13 real-spectrum molecule is `is_train_mol`. Its
AUC of 0.567 reflects the hard-negative rivals: they have no spectrum, and the answer always has one. The trainer
caps enveda-180-only answer slates at 25% and acyclic pairs at 25% of each batch. Pair spectra contain no enveda-180
spectrum.

**Formula rule.** Formulas use the W13 / dev04 neutral form: RDKit's formula without the charge suffix, with the net
formal charge taken off H. Under a charged formula string (for example `C5H14NO+`), the M2 tokenizer assigns no peak
(unit test).

## CPU smoke (0.0 CU)

200 steps on the real pack at d=128, 2 layers per block (2.32M parameters), 8 slates + 4 pairs per step, lr 1e-3,
4 DataLoader workers. Run time 224 s, peak RSS 2.1 GiB.

- `pipeline/model_health.py build/orth_diffcross_v2/smoke/ckpt_step200.pt.record.json`: **PASS**. 21 module groups;
  the smallest relative L2 change is 0.0191 (`ce_norm_proj`). `tau` = 0.988 in [0.05, 5.0]. Smallest conditioning row
  norm: adduct 0.518, CE kind 0.526, polarity 0.554. Every conditioning norm is non-zero.
- Checkpoint SHA-256 `f7585084248e245fb2bb2245eae964068b3bdd261b36dfc8801588d7af4e340d` (28,124,496 bytes); record
  SHA-256 `34461593fef3fcc9d200291fe58e423761ca9c469ae8f456d7fbb82fa4af75dc`.
- Batch caps seen: e180-only slate share <= 0.25, acyclic pair share <= 0.25, 0 enveda-180 pair spectra.
- Validation readings at step 200 (infrastructure only): slate NLL 0.973 (log K 1.557), pair NLL 0.614, twin T
  mean 1.10, T > 0 share 0.652, blind KL 0.0000.

## S_sel smoke (30 molecules, 0.0 CU)

`score_s_sel.py --max-molecules 30` on the smoke checkpoint (2,565 rows, 2,491 nodes, 68 query spectra):

- 100% of rows scored with finite values; P3 blind max |S| = 0.0; P3 stereo max |dS| = 0.0 (1,882 rows changed by
  stereo stripping).
- 670 slates (54 bridge slates); all 30 contexts connected; minimum overlap of consecutive local windows = 4.
- The least-squares and Plackett-Luce potentials agree (Pearson 0.997).
- Locked paths opened: 0. Dev04 answers found in the pack: 0. Scorecard path (P1 donors, P3, 20 knockoffs, exposure
  difference-in-differences) runs end to end in 116 s on CPU.
- P2 had no shared-formula groups among 30 molecules. A separate check on 330 S_sel molecules scored all 6 twin pairs
  (finite) with 0 locked paths.
- TIMS Bench: by default the scorer reads `up_to_3_spectra.parquet` (no adduct labels, so the unknown rows are used).
  `--tims-bench-queries conditional_adducts` reads the cube's answer-mass-inferred view, for parity only (board #106).

## Colab launcher

`colab_launch.py -s s1b-diffcross-v2 --dry-run`: status ok, H100 -> A100 -> L4 with 4 allocation rounds, pack SHA-256
checked locally and again on the VM, `--ckpt-every 500`, checkpoint sync every 1800 s, `python -u`. The default
budget is 25 CU; the worst case is 24 CU on an H100 (4,800 s timeout). SIGTERM raises KeyboardInterrupt before
`run_colab_job`, so an outer `timeout` still downloads outputs and stops the VM with the session's isolated config.
The trainer aborts (exit 3) when the projected cost exceeds 1.25 x the budget, checking at step 100 and every 250
steps after. It saves and exits (exit 4) at the wall limit.

**Resume (review fix, board #114).** `last.pt`, `init_snapshot.pt`, `last.pt.record.json` and `val_log.jsonl` are
synced every 1800 s to `<out-dir>/sync/`. They are also downloaded directly at cleanup, before the VM stops, to
`<out-dir>/final/`. The output tarball exists only after the trainer returns, so an interrupted run would otherwise
lose `init_snapshot.pt`. `--resume-from <out-dir>/final` (or `/sync`) uploads `last.pt` and `init_snapshot.pt`, and
the remote command puts them into the output directory before training. The trainer then continues from `last.pt`
and still measures model health against the original initialization. A resume without `init_snapshot.pt` fails with a
clear message. Unit tests cover the sync and download lists, the upload, the restore step run in bash, and the
missing-file error.

The GPU step time is not measured. 12,000 steps fit the default budget on an H100 only at <= 0.36 s per step. Set the
step count from the first projection, or resume from `last.pt`.

## Reproduce

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  .venv/bin/python -I pipeline/orth_diffcross_v2/pack_builder.py --out build/orth_diffcross_v2
nice -n 10 .venv/bin/python -I -u pipeline/orth_diffcross_v2/train.py --pack build/orth_diffcross_v2/pack_diffcross_v2 \
  --out build/orth_diffcross_v2/smoke --max-steps 200 --ckpt-every 100 --eval-every 100 --batch-slates 8 --batch-pairs 4 \
  --d 128 --n-heads 4 --gine-layers 2 --gattn-layers 2 --spec-layers 2 --cross-layers 2 --cmp-layers 2 --lr 1e-3 \
  --warmup 20 --workers 4 --val-slates 256 --val-pairs 256 --resume none
.venv/bin/python -I pipeline/model_health.py build/orth_diffcross_v2/smoke/ckpt_step200.pt.record.json
nice -n 10 .venv/bin/python -I pipeline/orth_diffcross_v2/score_s_sel.py --ckpt build/orth_diffcross_v2/smoke/ckpt_step200.pt \
  --pack build/orth_diffcross_v2/pack_diffcross_v2 --out-dir build/orth_diffcross_v2/s_sel_smoke --max-molecules 30 --n-boot 200
.venv/bin/python -I pipeline/orth_diffcross_v2/colab_launch.py -s s1b-diffcross-v2 --dry-run
```


## Stage 1B Colab Pilot Run and Full `S_sel` Evaluation (`DROP` -> Motivated `F2-DiffCross-v3`)

- **Training:** Colab L4 (`orth-diffcross-v2-p2`, `19.02 CU`, `9,789` steps, clean wall-limit checkpoint, `pipeline/model_health.py PASS` across all 21 module groups — see `pilot_model_health.json` and `pilot_val_log.jsonl`). Best held-out validation slate NLL reached `0.6512` vs `log K = 1.5379` (`57.7%` of `log K` at step 8,000), Twin-Swap `T_mean = +3.842`, blind KL `-2.4e-9`.
- **Full `S_sel` Evaluation:** `2,052` molecules (`155,856` rows, `350,080` unique slates scored on Colab T4 in `1.34 CU`; `0` locked paths opened — see `pilot_s_sel_scorecard.json`, total spend `20.36 CU`).
- **Purity & Anti-Shortcut:**
  - `P3 spectrum-blind max |diff| = 0.0` (`PASS`)
  - `P3 stereo-invariance max |diff| = 0.0` (`PASS`)
  - `exposure_did_vs_flare_v2 (train_pos) = -0.0905 [-0.1649, -0.0111]` (`PASS` strict and S0-2)
  - `P2 Twin-Swap`: Public natural products `mean T = +2.316 [+1.706, +3.044]` (`84.7%` positive, `PASS`); GNPS timsTOF stress `mean T = +1.938` (`66.8%` positive, `PASS`).
  - `P1 spectrum-centered paired dNLL`: `+0.00333 [-0.00247, +0.00930]` (`p = 0.136`, `FAIL`; donor support sparse on Enveda `15/105`).
- **Orthogonality & Explanatory Power:**
  - Standalone `S_sel`: Enveda natural products `+0.399 nats` (`9.08%` log K), Public natural products `+0.290 nats` (`6.71%` log K), GNPS timsTOF stress `+0.772 nats` (`19.09%` log K), TIMS Bench plant standards `+0.171 nats` (`3.73%` log K, plain view).
  - Orthogonality: `1 - R^2_nl(B_full) = 0.7127`, `1 - R^2_nl(B_neural) = 0.8612`, close-isomer error kappa `< 0.093` against all neural channels, `d_eff: 2.83 -> 3.36`, **knockoff PASS** (`+0.00281` vs `q95 = 0.00158`).
  - Axis C (`B_full` native): union `NP_eq = +0.00171 [-0.00226, +0.00606]` (`p = 0.217`, positive on all 4 datasets: Enveda `+0.00201`, Public NP `+0.00141`, GNPS `+0.00347`, TIMS Bench `+0.00914`), nonlinear `NP_eq = +0.01389 [+0.00484, +0.02358]` (`p = 0.0005`). `B_spec` native union `NP_eq = -0.00085 [-0.00329, +0.00138]`.
- **Verdict (`DROP`) & Root-Cause Diagnosis:** Missed the Stage-1 Pilot Gate (`+0.004` on `B_full` native union and `+0.015` on `B_spec`). Forensics identified two concrete bottlenecks: (1) cold-start base discrimination (`0.742` Enveda / `0.691` Public NP all-pair AUC vs `0.919` / `0.884` for `W13-C1`), and (2) 1D chain slate decay (`diameter O(N/4)` caused standalone `% log K` on Public NP to fall from `+22.1%` at `K <= 8` to `+4.7%` at `K > 80`). Both are directly addressed in `F2-DiffCross-v3`.
