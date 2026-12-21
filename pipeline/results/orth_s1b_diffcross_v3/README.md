# F2-DiffCross-v3: build record (Stage 1B, Track A v3) — INFRA, stopped before GPU compute

**Status:** built and tested on CPU only, with 0 CU spent. No Colab session was started. No CASMI file, confirmatory-split
row, `sealed_1_3` row or external-check row was read. No rank-cutoff statistic was computed.

## What it is

The package is `pipeline/orth_diffcross_v3/`. It makes no edit to `pipeline/config.py`, `pipeline/isomer_rank/stage.py`,
`pipeline/subformula_ranker/` or `pipeline/flare/`. It reuses the v2 pack (`pack_diffcross_v2`, tarball SHA-256
`e63068c6…b6fa8`, see `pack_manifest_v2.json`) without a rebuild.

v3 fixes the two root causes measured in the v2 pilot:

1. **Cold start → warm start.** Both towers load strictly from `w13c1_subformula_v2_last.pt` (SHA-256
   `9d0b1839…dc3dc`, `casmi_files_read: 0`, `use_instrument_token: false`):
   - The spectrum tower takes 110 `spec_encoder.*` tensors. The unused Head-2 projections are dropped. It returns
     `cls_out`, `peak_out` and `peak_weights`, bit-exact with `SubformulaSpectrumEncoder.forward` (tested).
   - The atom tower takes 69 `mol_encoder.graphormer.*` tensors. Each molecule is featurized with
     `featurize_compact_graph(smiles, canonicalized=True, strip_stereo=True)`. A residual LayerNorm projection maps
     256 → 384.
   - Molecules with more than 100 heavy atoms are rejected deterministically. In training, such slates and pairs are
     filtered out. In evaluation, such nodes stay out of every slate and get potential exactly 0.
   - The W13 `scorer` is not used. Every logit goes through the comparative head, and z = real − blind.
2. **1-D chain slates → expander slates.** `structure_slates_expander` makes local windows (8 wide, stride 4, along the
   Tanimoto nearest-neighbour path) plus 2 deterministic global coprime-stride rounds. At N = 100:
   - co-occurrence diameter is ≤ 2 (tested for all N up to 100);
   - the Fiedler value is at least 10× v2's (tested);
   - there are about 0.5·N slates.

   The least-squares potential stays exact: planted potentials are recovered with error below 1e-11 (tested).

The comparative head:
- diff-atom tags (u5, with hop distances from `spatial_pos`);
- 2-layer atom → [CLS, peaks] cross-attention;
- a peak → atom summary weighted by 0.5·W13 gate + 0.5·√relative intensity, contrasted against the slate;
- full-atom MaxSim and diff-atom MaxSim (u⁽²⁾-weighted), each contrasted against the slate;
- FragCrossAttn with φ = (M, U, M·w, U·w);
- a 3-layer comparative transformer with no positional embedding;
- the head output divided by τ ∈ [0.05, 5].

The blind twin is the same head run with one fully masked peak slot. Its CLS attends only to itself, and `peak_out`
is exactly 0 (tested). z is zero-meaned per slate and is exactly 0 when there are no peaks.

Training (`train.py`):
- all 29.56M parameters are unfrozen (15.01M of them in the backbones);
- AdamW with backbone LR 5e-5 and head LR 3e-4, 500-step warmup then cosine decay;
- gradient clipping 1.0, bf16 autocast on GPU, optional `--grad-checkpointing`;
- a graph LRU cache of 60,000 molecules per worker, 4 workers;
- the v2 loss and caps are unchanged (e180 ≤ 25%, acyclic ≤ 25%, conditioning dropout 0.10);
- a counter-based sampler with exact resume (`--resume-from`, tested bit-exact);
- a model-health record with 6 backbone groups and 10 head groups.

## CPU smoke results (this branch)

| Check | Result |
|---|---|
| Real pack, full-size warm-started model, 120 steps (4 slates + 2 pair groups per step, backbone LR 5e-4, head LR 1e-3), 192 s | `model_health.py` **PASS**. All 16 groups moved ≥ 1% (lowest: spectrum conditioner 1.94%, Graphormer 3.85%). τ = 0.996, far from both bounds. Loss fell from 2.97 to 1.96. `smoke_real120_*` |
| Same, 20 steps | All groups moved except the spectrum conditioner (0.80% < 1%: only a few of its 52 adduct rows are touched in 20 small steps). Hence the 120-step variant above. `smoke_real20_*` |
| S_sel end-to-end, first 20 molecules, warm-started 120-step checkpoint, local CPU | 1,733 rows, **100% finite**; blind max \|z\| **0.0** (potentials and 128 scored jobs); stereo max diff **0.0** (1,283 rows change under stereo stripping); **0 locked paths opened**; 20 contexts, all connected, **maximum diameter 2.0**, 0.4986 slates per node; least-squares vs Bradley-Terry Pearson 0.9995. `smoke_s_sel20_scorecard.json` |
| `colab_launch.py --dry-run` | **ok**, 0 CU. H100 → A100 → L4, worst case 24.0 CU within the 25 CU budget; both SHA-256s are checked remotely. `colab_launch_dry_run.json` |

The smoke run's exposure-DiD number (15 seen rivals, a 120-step model) carries no information. It is in the JSON only to
show that the code path runs.

## Tests

`pipeline/tests/test_orth_diffcross_v3.py` has 55 tests: 53 fast and 2 slow. All pass.

- **(a)** Strict, bit-exact warm start; refusal of a checkpoint with the instrument token or CASMI reads; spectrum tower
  bit-exact; blind CLS; stereo-free graphs; atom-order invariance; z unchanged by stereo annotations.
- **(b)** No peaks gives z exactly 0; z is zero-mean and equivariant under candidate permutation (model and collator);
  z is invariant to atom permutation inside graphs; the config forbids the instrument token and `strip_stereo=False`.
- **(c)** Gradients reach every conditioning row: adduct (including unknown 51), energy (including unknown 30),
  polarity 0/1, stepped 0/1. Gradients also reach every Graphormer and spectrum-transformer parameter.
- **(d)** Expander cover, connectivity and diameter ≤ 2; Fiedler ≥ 10× v2 at N = 100; least-squares recovery
  below 1e-11; potentials independent of node order; excluded nodes get 0.
- **(e)** Sampler caps; bounded cache; model health after CPU steps; exact resume; a slow test with the real-pack
  warm-started smoke.
- **(f)** A slow test with the 20-molecule S_sel smoke.
- **(g)** Launcher dry run, SHA refusal, sync and retry, resume, SIGTERM unwinding; eval-launcher arguments; package
  purity checks.

`scripts/run_tests.sh fast`: 1,557 passed, 16 skipped, 2 failed. The 2 failures were
`test_infra_swarm_perf::test_threading_guard_mp_worker_initializer_in_pools` and
`test_w9g_metasci_wire::test_real_reference_metasci_overlay_under_5s`. They ran while my CPU smokes ran in parallel,
and both pass when run alone. Neither touches this package.

## Next step (needs the coordinator's GPU approval)

```
.venv/bin/python -I pipeline/orth_diffcross_v3/colab_launch.py -s s1b-diffcross-v3 --max-steps 10000
.venv/bin/python -I pipeline/orth_diffcross_v3/eval_colab_s_sel.py --ckpt <out>/final/last.pt --out-dir <eval> -s s1b-dc3-eval
```

Real-batch throughput on the GPU is not yet measured: the default is 48 slates and 16 pair groups per step. If H100 is
not available, the launcher falls back to A100 or L4. On L4, `--train-arg=--grad-checkpointing=on` may be needed.


## Stage 1B Colab A100 Pilot Run and Full `S_sel` Evaluation (`DROP`)

- **Training:** Colab A100 (`orth-diffcross-v3-p1`, `17.74 CU`, `10,000` steps in `4,532 s`, `pipeline/model_health.py PASS` across all 16 module groups: `mol_graphormer = 6.04%`, `spec_transformer = 9.36%`, `spec_conditioner = 2.37%`, `u_proj = 39.2%`, `atom_peak_cross = 51.4%`, `maxsim = 66.1%`, `tau = 1.032` in `[0.05, 5.0]`; see `pilot_model_health.json` and `pilot_val_log.jsonl`). Held-out validation reached `val_slate_nll = 0.4529` (`70.6%` of `log K = 1.5379` at step 8,000; `0.4648` at step 10,000), `val_twin_T_mean = +5.90` (`78.5%–80.0%` positive), and `val_blind_kl = 5.1e-7`.
- **Full `S_sel` Evaluation:** `2,052` molecules (`155,856` rows, `667,812` expander slate jobs scored on Colab L4 in `1.12 CU`; `18.86 CU` total spend, `0` locked paths opened, `100%` of contexts at `diameter <= 2.0`, `0` unfeaturizable nodes — see `pilot_s_sel_scorecard.json`).
- **Purity & Standalone Leap:**
  - `P3 blind = 0.0` (`PASS`), `P3 stereo = 0.0` (`PASS`), `exposure_did (train_pos) = +0.0118 [-0.0463, +0.0721]` (`PASS` strict and S0-2), `P2 Twin-Swap Public NP = +6.05 [+4.74, +7.50]` (`89.5%` positive, `PASS`).
  - Standalone `S_sel` tripled over cold-start v2: Enveda natural products `+1.182 nats` (`26.9%` log K), Public natural products `+0.898` (`20.8%`), GNPS timsTOF stress `+1.233` (`30.5%`), TIMS Bench plant standards `+0.317` (`6.9%`, plain view), tautomer-clean close-isomer AUC `0.7459`.
- **Axis B & Axis C (`DROP`):**
  - Orthogonality fell after warm-starting from `W13-C1`: `1 - R^2_nl(B_full) = 0.5976`, `1 - R^2_nl(B_neural) = 0.6276` (down from `0.861` in v2), `kappa(w13_t07_h2) = 0.244`, `d_eff: 2.83 -> 3.05`.
  - `B_full` native union `NP_eq = -0.000001` (`linear = -0.000001`, `nonlinear = +0.00669 [+0.00177, +0.01198]`, `S* nonlinear = +0.01085 [+0.00650, +0.01611]`), `B_full` rank-normal union `+0.00017 [-0.00155, +0.00174]`, `B_spec` native union `+0.00221 [-0.00244, +0.00673]`, knockoffs `FAIL`.
- **Conclusion:** Together with `F1-AcqMix-v2`, `F8-SpecPMI`, and `F2-DiffCross-v2`, this decisively closes the `de novo` spectrum-to-molecule branch against `B_full`'s six existing neural models and focuses all Stage 2 and deployment compute on our verified breakthrough **`F7-AnaCross`** (measured structural-relative cross-spectrum comparison).
