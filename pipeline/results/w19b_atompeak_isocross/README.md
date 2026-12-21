# Wave 19B (`w19b_atompeak_isocross`): AtomPeak-IsoCross v1

**Verdict:** `DROP` (stopped cleanly at the Phase 0 Epoch-4 kill-gate on Colab A100; total GPU spend `~7.9 CU` across both runs, saving `~27 CU` of the `35 CU` cap; `0` CASMI reads, `0` `sealed_1_3` reads, `0` `S_conf` reads).

## Hypothesis

A pure 2D-graph Graphormer + exact-mass MS2 peak SwiGLU Transformer with bidirectional `Atom <-> Peak` cross-attention and permutation-equivariant `K`-candidate Set-Attention (`13.56M` params, zero fingerprints, zero stereochemistry, no `instrument_token`), trained on `IK14`-disjoint same-formula hard-negative slates balanced between annotated/COCONUT and PubChem-only decoys with Soft-Tanimoto KL and nearest-mass wrong-spectrum neutralization, could provide a fifth orthogonal neural spectral paradigm with zero database-prior shortcut on top of `0.501` (`w18_0500_lse_fiora_v2`).

## Setup and Engineering Highlights

- **Zero-leakage data:** Reused the `w18b` `IK14`-disjoint training pack (`247,583` train / `12,857` val molecules, `1.40M` spectra, `0` overlap with all `15,953` banned keys). Built `build/w19b_atompeak_isocross/isomer_slates.npz` (`39.86 MiB`, `allow_pickle=False`, SHA-256 `fa83656126fc...`, `246,921` train / `12,826` val `K >= 2` slates, `46.66%` annotated/COCONUT vs `53.34%` PubChem-only decoys, `0` ban/val/self leakage, `0` stereo markers).
- **Pre-GPU review and fixes:** Passed fresh read-only Claude Opus 5.5 high Round-2 review (`fef2aabd`) after replacing threaded batch building with a persistent fork multiprocessing `DataLoader` (`0.0118 s/batch` warm, `10.5x` speedup) and aligning `eval_w19b_dev04_boardsim.py` strictly against `0.501`.
- **Early divergence bug caught at minute 6 (`1.26 CU`):** Caught a `clamp(max=0.0)` subgradient-zeroing bug in `pool_multi_spectrum_scores` during the first A100 launch, immediately stopped the VM, fixed the bug and added an exact gradient regression test in `e4370561` (`23/23` tests passing), then ran Phase 0 cleanly on A100 (`6.62 CU` account delta including concurrent sibling L4 session, `2,177s` total wall-clock).

## Phase 0 Kill-Gate Results (Epoch 4, 10,000 steps)

Checkpoint: `build/w19b_atompeak_isocross/colab_out/phase0/atompeak_ep04.pt` (`54,352,942` bytes, SHA-256 `72d823d6cc899a4efc14de32aed78c7e9a1e71d7ee99f689ec044e5ef02167a9`, `pipeline/model_health.py PASS`, `min_rel_l2 = 0.3890`).

Training converged smoothly on the `K = 16` `IK14`-disjoint validation slates (`val_mrr_final`: `0.3572 -> 0.4105 -> 0.4838 -> 0.5397`, `val_top1(ind/set/fin) = 0.321 / 0.334 / 0.339`, `val_real_auc = 0.8374`), with bit-exact `0.000000` train-vs-inference parity on identical spectra. However, Phase 0 **failed all three kill-gate checks** (`phase0_gate_decision.json`, `go = false`):

1. **Anti-shortcut / exposure gate FAILED:**
   - Validation wrong-spectrum AUC drifted upward every epoch (`0.573 -> 0.587 -> 0.598 -> 0.5986`, failing `[0.44, 0.56]`), and `<= 3 mDa` mass-matched wrong-spectrum AUC reached `0.6170` (`n = 1,363`).
   - On `S_sel` (Phase-0 natural product datasets, `58,953` aligned rows, `population="sel"`, `0` `S_conf` reads), `exposure_did` vs `FLARE v2` failed strictly on both `train_pos` (`+0.1417 z`, 95% CI `[+0.0659, +0.2127]`, upper bound `> +0.10 z` FAIL) and `real_non_e180` (`+0.1416 z`, 95% CI `[+0.0662, +0.2149]` FAIL).
2. **Standalone and blend signal gate FAILED (`eval_phase0_report.json` & `phase0_forensic_audit.json`):**
   - **Enveda natural products** (`n = 166` same-formula): `ap_final_sf_lse` `SF_AUC = 0.7269`, `SF_MRR@25 = 0.1065` (`enveda_best_mrr25 = 0.0869`, 75/25 blend vs `GLACIER v2` `-0.00218`), trailing `GLACIER v2` (`0.9380 / 0.5477`), `ens4` (`0.9178 / 0.4701`), `FIORA v2` (`0.9128 / 0.4639`), and `FLARE v2` (`0.9106 / 0.3548`).
   - **TIMS Bench plant standards** (`n = 17`): `ap_final_sf_lse` `SF_AUC = 0.7710`, `SF_MRR@25 = 0.0630` (`ap_ind_lse` `0.7712 / 0.0730`) vs `FIORA v2` (`0.9057 / 0.5021`) and `GLACIER v2` (`0.8788 / 0.2967`).
   - **Public natural products** (`n = 795`): `ap_final_sf_lse` `SF_AUC = 0.7085`, `SF_MRR@25 = 0.1496` vs `GLACIER v2` (`0.9185 / 0.5152`) and `FIORA v2` (`0.9116 / 0.4913`).
   - Although the scores are genuinely orthogonal to all four existing paradigms (median per-molecule Spearman `+0.26 to +0.37`), the standalone ranking gap (`~0.20` AUC and `~0.35-0.44` MRR@25 behind existing models) is too large to help `0.501`.
3. **Exact CUDA stereo check (`p3_ok = false`):**
   - `p3_empty_max_abs = 0.0` and `p3_empty_spread = 0.0` passed exactly, while `p3_stereo_max_abs_diff = 2.384e-7` (1 float32 ULP in `pool_multi_spectrum_scores` on CUDA because `infer_dev04.py` broadcast unique 2D structures `(S_m, U) -> (S_m, K)` before pooling rather than pooling unique `U` first).

## Forensic Root Cause (`phase0_forensic_audit.json`)

Evaluating `atompeak_ep04.pt` on `160` `val_non_e180` slates split by decoy source explains both the validation-to-Enveda gap and the exposure failure:

| Head | Real AUC (bio/annotated decoys) | Real AUC (PubChem-only decoys) | Wrong-Spec AUC (bio/annotated) | Wrong-Spec AUC (PubChem-only) |
|---|---:|---:|---:|---:|
| `s_ind` | `0.7319` | `0.8209` | `0.5394` | `0.6240` |
| `s_final` (`0.5 ind + 0.5 set`) | `0.7368` | `0.8396` | `0.5579` | `0.6500` |

1. **Molecular-prior shortcut survived balanced slates and wrong-spectrum KL:** Even with zero fingerprints, `46.7%` annotated decoys, and `w_wrong_kl = 0.25`, discriminative listwise ranking against `53.3%` PubChem-only decoys learned a `+0.15` AUC library-likeness prior (`wrong_auc = 0.650` on PubChem-only vs `0.558` on bio decoys), and `set_head` amplified that prior (`0.624 -> 0.650`). On bio/annotated val decoys, `real_auc = 0.7368` matches Enveda (`0.7269`) almost exactly, proving zero unexpected domain shift—the inflated `val_real_auc = 0.837` was driven by the PubChem-only shortcut.
2. **Information-theoretic supervision bottleneck:** Forward simulators (`GLACIER v2`, `FIORA v2`, `ICEBERG`, `FLARE v2`) receive dense per-peak fragmentation targets (`48-256` fragments per spectrum) and never compare real-library positives against obscure decoys during training (yielding `exposure_did = -0.02 z PASS` and `0.91-0.94` Enveda AUC). By contrast, a pure discriminative cross-attention ranker trained only on 1 scalar 16-way listwise label per molecule receives far less fragmentation physics signal per step while remaining structurally exposed to candidate-distribution bias (`+0.142 z FAIL`).

## Artifacts

- [phase0_gate_decision.json](phase0_gate_decision.json)
- [eval_phase0_report.json](eval_phase0_report.json)
- [atompeak_ep04.record.json](atompeak_ep04.record.json)
- [train_summary_phase0.json](train_summary_phase0.json)
- [phase0_forensic_audit.py](phase0_forensic_audit.py) and [phase0_forensic_audit.json](phase0_forensic_audit.json)
- [slates_manifest.json](slates_manifest.json), [colab_launch_plan.md](colab_launch_plan.md), [summary.json](summary.json)
