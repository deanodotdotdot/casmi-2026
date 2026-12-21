"""Comprehensive CPU unit tests for GLACIER trainer, observability, gate, and negative-mode chemistry fixes.

Covers:
  1. Size-bucket microbatch gradient scaling (equal per-molecule effective gradient across base, base//2, base//4).
  2. Stage 2 & Stage 3 step-0 eval-anchor parity (exact 0.0 anchor/distillation loss with dropout active).
  3. Stage 2 separate fragment vs intensity gradient-norm clipping & logging helper.
  4. Stage 3 tau=0.12 grad-norm balance, per-module grad norms, clip_rate, rival_std, and per-energy exp(H).
  5. Stage 3 energy_dropout_mode ('off', 'unknown_token', 'merged', 'legacy_35').
  6. Cosine schedule min_lr_ratio=0.01, SelectionSmoother, rebalanced selection scores, and TopKCheckpointManager.
  7. Non-saturating gate_type='softplus' step-0 parity, large-x gradient, and strict=True save/load round-trip.
  8. Negative-mode adduct_ion_channels=True (HCOO-, Cl-, [F+Cl]-) selectivity, step-0 parity, grad flow, and round-trip.
  9. pluskal_ms2 m/z 173.54 contaminant filter, precursor downweighting, timsTOF [M+Cl]- upsampling, and stratified Gate reporting.
 10. Strict backward compatibility on installed s3_arm3.pt, s2_neg.pt, and glacier_msg.ckpt (strict=True + bit-identical outputs).
 11. End-to-end Stage 3 CLI observability smoke test verifying log.jsonl & top-K checkpoint retention.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
POS_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
S3_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_stage3" / "scripts"
NEG_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"
for p in (POS_SCRIPTS, S3_SCRIPTS, NEG_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluate_neg_gate as ENG  # noqa: E402
import neg_common as NC  # noqa: E402
import stage2_train as S2  # noqa: E402
import stage3_train as S3  # noqa: E402
import train as S1  # noqa: E402
import train_neg as S1N  # noqa: E402
import pipeline.glacier as G  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier import timstof as T  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
SALICYLIC = "O=C(O)c1ccccc1O"

S3_ARM3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"


# ------------------------------------------------------------------------------------------------ 1. Microbatch scaling


def test_microbatch_loss_scaling_equal_per_molecule_gradient_and_bucket_weights():
    """Verify microbatch_loss_scale eliminates 2x/4x size-bucket gradient distortion to atol=1e-6."""
    torch.manual_seed(0)
    base_batch = 16
    x = torch.randn(base_batch, 8)
    y = torch.randn(base_batch, 4)

    def _accum_grad(chunk_sizes: list[int], scale_enabled: bool) -> torch.Tensor:
        w = torch.zeros(8, 4, requires_grad=True)
        cur = 0
        for bs in chunk_sizes:
            xb = x[cur : cur + bs]
            yb = y[cur : cur + bs]
            cur += bs
            loss = ((xb @ w - yb) ** 2).mean()
            sc = S1.microbatch_loss_scale(bs, base_batch, grad_accum=1, enabled=scale_enabled)
            (loss * sc).backward()
        assert w.grad is not None
        return w.grad.detach().clone()

    g_full = _accum_grad([16], scale_enabled=True)
    g_half = _accum_grad([8, 8], scale_enabled=True)
    g_quarter = _accum_grad([4, 4, 4, 4], scale_enabled=True)
    g_mixed = _accum_grad([8, 4, 4], scale_enabled=True)

    assert torch.allclose(g_half, g_full, atol=1e-6, rtol=0.0)
    assert torch.allclose(g_quarter, g_full, atol=1e-6, rtol=0.0)
    assert torch.allclose(g_mixed, g_full, atol=1e-6, rtol=0.0)

    # Confirm unscaled legacy mode inflates quarter microbatches by 4x!
    g_quarter_legacy = _accum_grad([4, 4, 4, 4], scale_enabled=False)
    assert torch.allclose(g_quarter_legacy, g_full * 4.0, atol=1e-6, rtol=0.0)

    # Verify effective_bucket_weights reporting across small (<=25), 61-75, and 76-100 heavy-atom buckets
    heavy_all = np.array([20] * 32 + [70] * 32 + [90] * 32, dtype=np.int32)
    batches = [
        np.arange(0, 32),      # 1 full batch of 32 (<=25)
        np.arange(32, 48),     # 2 half batches of 16 (61-75)
        np.arange(48, 64),
        np.arange(64, 72),     # 4 quarter batches of 8 (76-100)
        np.arange(72, 80),
        np.arange(80, 88),
        np.arange(88, 96),
    ]
    bw_fixed = S1.effective_bucket_weights(batches, heavy_all, base_batch=32, scale_microbatch=True)
    bw_legacy = S1.effective_bucket_weights(batches, heavy_all, base_batch=32, scale_microbatch=False)
    for key in ("1-25", "61-75", "76-100"):
        assert bw_fixed[key]["effective_weight_per_sample"] == pytest.approx(1.0, abs=1e-6)
    assert bw_legacy["1-25"]["effective_weight_per_sample"] == pytest.approx(1.0, abs=1e-6)
    assert bw_legacy["61-75"]["effective_weight_per_sample"] == pytest.approx(2.0, abs=1e-6)
    assert bw_legacy["76-100"]["effective_weight_per_sample"] == pytest.approx(4.0, abs=1e-6)


# ------------------------------------------------------------------------------------------------ 2. Step-0 eval anchor


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage2_and_stage3_step0_eval_anchor_exact_zero_with_dropout_active():
    """With dropout ON for the training pass, anchor_eval_mode=True gives exact 0.0 step-0 distillation/anchor loss."""
    torch.set_num_threads(2)
    torch.manual_seed(123)
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True)
    teacher = S2.FrozenFragmentTeacher(net)
    anchor = copy.deepcopy(net).eval().requires_grad_(False)

    smis = [gchem.normalize_smiles(s) for s in ("CCCCCC(=O)O", "CCCC(C)C(=O)O", "CCC(CC)C(=O)O")]
    feats = [T.features_of(s) for s in smis]
    batch = T.prepare(feats, [35.0] * 3, ["[M+H]+"] * 3, ["timsTOF"] * 3, net.inten_instruments)

    # --- Stage 2: fragment distillation ---
    S2.make_stage2_optimizer(net, 1e-5, 3e-5, 1e-5, 3e-5, 2e-3, 1e-4)
    net.dropout_joint(True, True)
    prop = net.proposals_with_logits(batch)
    tgts = []
    for i in range(3):
        nat = int(batch["num_atoms"][i].item())
        m = torch.zeros((2, nat), dtype=torch.float32)
        m[1, 0] = 1.0
        tgts.append({"cards": torch.tensor([0, 1], dtype=torch.long), "masks": m, "weights": torch.tensor([1.0, 2.0])})

    _, parts_noisy = S2.compute_stage2_frag_loss(
        net, batch, prop, tgts, teacher, distill_weight=0.25, anchor_eval_mode=False
    )
    loss_clean, parts_clean = S2.compute_stage2_frag_loss(
        net, batch, prop, tgts, teacher, distill_weight=0.25, anchor_eval_mode=True
    )
    assert parts_noisy["frag_distill"] > 1e-2, f"expected large dropout noise without eval mode, got {parts_noisy}"
    assert parts_clean["frag_distill"] < 1e-7, f"expected ~0.0 step-0 distill in eval mode, got {parts_clean}"
    assert parts_clean["frag_distill"] < parts_noisy["frag_distill"] * 1e-6
    # Dropout state must be restored to training mode
    assert net.root_module.training and net.inten_decoder.training
    assert loss_clean.requires_grad

    # --- Stage 3: intensity anchor ---
    S3.make_stage3_optimizer(net, inten_enc_lr=5e-6, inten_dec_lr=1.5e-5, gate_lr=5e-4, weight_decay=1e-4)
    net.dropout_joint(False, True)
    prop3 = net.proposals(batch)
    _, inten_train, vp_train, _ = net.spectrum_rows(batch, prop=prop3)
    pos_idx = torch.tensor([0], dtype=torch.long)

    ap_noisy, an_noisy = S3.compute_stage3_anchor(
        net, anchor, batch, prop3, pos_idx, inten_train, vp_train, anchor_eval_mode=False
    )
    ap_clean, an_clean = S3.compute_stage3_anchor(
        net, anchor, batch, prop3, pos_idx, inten_train, vp_train, anchor_eval_mode=True
    )
    assert float(ap_noisy.item()) > 1e-4 or float(an_noisy.item()) > 1e-4
    assert float(ap_clean.item()) < 1e-7, f"expected ~0.0 step-0 anchor_pos, got {ap_clean.item()}"
    assert float(an_clean.item()) < 1e-7, f"expected ~0.0 step-0 anchor_neg, got {an_clean.item()}"
    assert net.inten_decoder.training and not net.root_module.training

    # Verify gradients flow through anchor_eval_mode once student weights diverge slightly
    with torch.no_grad():
        net.output_map.bias.add_(0.25)
    ap_moved, an_moved = S3.compute_stage3_anchor(
        net, anchor, batch, prop3, pos_idx, inten_train, vp_train, anchor_eval_mode=True
    )
    assert float(ap_moved.item()) > 0.0
    (ap_moved + an_moved).backward()
    assert net.output_map.bias.grad is not None and float(net.output_map.bias.grad.norm().item()) > 0.0


# ------------------------------------------------------------------------------------------------ 3. Stage 2 split clipping


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage2_separate_fragment_and_intensity_grad_clipping():
    """Disjoint fragment and intensity parameter groups clip independently without cross-stage shrinkage."""
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O",), own_encoder=True)
    _, all_params = S2.make_stage2_optimizer(net, 1e-5, 3e-5, 1e-5, 3e-5, 2e-3, 1e-4)
    frag_p, inten_p = S2.split_stage2_param_groups(net)
    assert len(frag_p) > 0 and len(inten_p) > 0
    assert set(id(p) for p in frag_p).isdisjoint(set(id(p) for p in inten_p))
    assert len(frag_p) + len(inten_p) == len(all_params)

    # Inject huge gradient into fragment stage (norm=10.0) and small gradient into intensity stage (norm=0.4)
    for p in all_params:
        p.grad = torch.zeros_like(p)
    frag_p[0].grad.view(-1)[0] = 10.0
    inten_p[0].grad.view(-1)[0] = 0.4

    info = S2.clip_stage2_grad_norms(frag_p, inten_p, frag_max_norm=1.0, inten_max_norm=1.0)
    assert info["grad_norm_frag"] == pytest.approx(10.0, abs=1e-5)
    assert info["grad_norm_inten"] == pytest.approx(0.4, abs=1e-5)
    assert info["clipped_frag"] == 1.0 and info["clipped_inten"] == 0.0
    # Fragment stage clipped to 1.0; intensity stage completely untouched at 0.4!
    assert float(frag_p[0].grad.norm().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(inten_p[0].grad.norm().item()) == pytest.approx(0.4, abs=1e-5)


# ------------------------------------------------------------------------------------------------ 4. Stage 3 grad balance & diagnostics


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage3_tau012_grad_balance_module_norms_exp_h_and_rival_std():
    """Verify tau=0.12 + lambda_rank=0.5 calms rank grad norm vs legacy tau=0.05, and test module norms, exp(H), rival_std."""
    torch.set_num_threads(2)
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True)
    anchor = copy.deepcopy(net).eval().requires_grad_(False)
    _, params = S3.make_stage3_optimizer(net, 5e-6, 1.5e-5, 5e-4, 1e-4)
    net.dropout(False)

    smis = [gchem.normalize_smiles(s) for s in ("CCCCCC(=O)O", "CCCC(C)C(=O)O", "CCC(CC)C(=O)O")]
    batch = T.prepare([T.features_of(s) for s in smis], [35.0] * 3, ["[M+H]+"] * 3, ["timsTOF"] * 3, net.inten_instruments)
    cut_bin = torch.tensor([int(math.floor(115.5 * S3.SCALE)) + 1] * 3, dtype=torch.long)
    tgt_bin = torch.zeros((3, S3.TERM_MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((3, S3.TERM_MAX_PEAKS), dtype=torch.float32)
    for m_idx, mz_val in enumerate([57.07, 73.03, 99.08]):
        tgt_bin[:, m_idx] = int(math.floor(mz_val * S3.SCALE)) + 1
        tgt_w[:, m_idx] = 1.0 / math.sqrt(3.0)

    prop = net.proposals(batch)
    masses, inten, vp, _ = net.spectrum_rows(batch, prop=prop)
    scores = S3.fragment_cosine_sim(masses, inten, vp, cut_bin, tgt_bin, tgt_w)
    pos_idx = torch.tensor([0], dtype=torch.long)

    r_legacy, diag_l = S3.contrastive_group_loss(scores, [0, 3], tau=0.05)
    r_v2, diag_v2 = S3.contrastive_group_loss(scores, [0, 3], tau=0.12)
    recon = (1.0 - scores[pos_idx]).mean()
    # Perturb anchor slightly so anchor grad norm is non-zero
    with torch.no_grad():
        anchor.output_map.bias.add_(0.2)
    anc_p, anc_n = S3.compute_stage3_anchor(net, anchor, batch, prop, pos_idx, inten, vp, anchor_eval_mode=False)

    gn_legacy = S3.compute_component_grad_norms(1.0 * r_legacy, 1.0 * recon, 0.25 * anc_p + 0.10 * anc_n, params)
    gn_v2 = S3.compute_component_grad_norms(0.5 * r_v2, 1.0 * recon, 0.50 * anc_p + 0.20 * anc_n, params)
    # No .grad mutation from compute_component_grad_norms
    assert all(p.grad is None for p in params)
    assert gn_v2["grad_norm_rank"] < gn_legacy["grad_norm_rank"]
    assert gn_v2["grad_norm_recon"] > 0.0 and gn_v2["grad_norm_anchor"] > 0.0
    # On a hard isomer group (rivals >= positive, where legacy tau=0.05 explodes), tau=0.12 + lambda_rank=0.5 cuts grad norm > 4x!
    hard_scores = torch.tensor([0.55, 0.60, 0.58, 0.55], dtype=torch.float32, requires_grad=True)
    hl_leg, _ = S3.contrastive_group_loss(hard_scores, [0, 4], tau=0.05)
    hl_v2, _ = S3.contrastive_group_loss(hard_scores, [0, 4], tau=0.12)
    g_hard_leg = torch.autograd.grad(1.0 * hl_leg, [hard_scores], retain_graph=True)[0].norm().item()
    g_hard_v2 = torch.autograd.grad(0.5 * hl_v2, [hard_scores])[0].norm().item()
    assert g_hard_leg > 4.0 * g_hard_v2

    # Verify rival_std exact value
    scores_syn = torch.tensor([0.8, 0.2, 0.6, 0.4], dtype=torch.float32)
    _, d_syn = S3.contrastive_group_loss(scores_syn, [0, 4], tau=0.12)
    assert d_syn["rival_std"] == pytest.approx(float(np.std([0.2, 0.6, 0.4])), abs=1e-6)

    # Verify module_grad_norms decomposes full gradient accurately
    (0.5 * r_v2 + recon + 0.5 * anc_p).backward()
    mgn = S3.module_grad_norms(net)
    assert mgn["inten_root_module"] > 0.0 and mgn["inten_decoder"] > 0.0
    total_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None)
    mod_sq = mgn["inten_root_module"] ** 2 + mgn["inten_decoder"] ** 2 + mgn["gate"] ** 2
    assert math.sqrt(mod_sq) == pytest.approx(math.sqrt(total_sq), rel=1e-5)

    # Verify per-energy exp(H) helper across 20/35/40/60/80 eV and merged (NaN)
    inten_toy = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 99.0],  # 1 valid peak -> exp(H) = 1.0 (col 4 masked!)
            [0.5, 0.5, 0.0, 0.0, 0.0],   # 2 equal peaks -> exp(H) = 2.0
            [0.25, 0.25, 0.25, 0.25, 0.0],  # 4 equal peaks -> exp(H) = 4.0
            [1.0, 1.0, 1.0, 0.0, 0.0],   # 3 equal peaks -> exp(H) = 3.0
            [0.0, 0.0, 0.0, 0.0, 0.0],   # empty -> exp(H) = 0.0
            [0.5, 0.5, 0.0, 0.0, 0.0],   # NaN energy -> merged bin = 2.0
        ],
        dtype=torch.float32,
    )
    vp_toy = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]
    )
    eh_s: dict[str, float] = {}
    eh_c: dict[str, int] = {}
    S3.accumulate_exp_entropy_by_energy(eh_s, eh_c, inten_toy, vp_toy, [20.0, 35.0, 40.0, 60.0, 80.0, float("nan")])
    fin = S3.finalize_exp_entropy_by_energy(eh_s, eh_c)
    assert fin["20eV"] == pytest.approx(1.0, abs=1e-3)
    assert fin["35eV"] == pytest.approx(2.0, abs=1e-3)
    assert fin["40eV"] == pytest.approx(4.0, abs=1e-3)
    assert fin["60eV"] == pytest.approx(3.0, abs=1e-3)
    assert fin["80eV"] == pytest.approx(0.0, abs=1e-3)
    assert fin["merged"] == pytest.approx(2.0, abs=1e-3)


# ------------------------------------------------------------------------------------------------ 5. Energy dropout modes


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage3_energy_dropout_modes_off_unknown_merged_legacy35():
    """Verify energy_dropout_mode behavior and verify NaN unknown_token passes finite grads through TrainableGLACIER."""
    rng = np.random.default_rng(0)
    for ev in (10.0, 20.0, 40.0, 60.0, 80.0):
        # 'off' NEVER modifies energy even with drop_prob=1.0
        u, d = S3.resolve_query_energy(ev, "off", 1.0, rng, is_merged_spectrum=False)
        assert u == ev and d is False
        # 'legacy_35' with drop_prob=1.0 maps to 35.0
        u35, d35 = S3.resolve_query_energy(ev, "legacy_35", 1.0, rng, is_merged_spectrum=False)
        assert u35 == 35.0 and d35 is True
        # 'unknown_token' with drop_prob=1.0 maps to NaN
        un, dn = S3.resolve_query_energy(ev, "unknown_token", 1.0, rng, is_merged_spectrum=False)
        assert math.isnan(un) and dn is True
        # 'merged' preserves single-energy spectra and maps only merged spectra to NaN
        um_s, dm_s = S3.resolve_query_energy(ev, "merged", 1.0, rng, is_merged_spectrum=False)
        assert um_s == ev and dm_s is False
        um_m, dm_m = S3.resolve_query_energy(ev, "merged", 0.0, rng, is_merged_spectrum=True)
        assert math.isnan(um_m) and dm_m is True

    # Confirm NaN collision energy runs through TrainableGLACIER forward + backward with finite gradients!
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O",), own_encoder=True)
    params = net.trainable(encoder=True)
    batch = T.prepare([T.features_of(gchem.normalize_smiles(ASPIRIN))], [float("nan")], ["[M+H]+"], ["timsTOF"])
    m, it, vp, _ = net.spectrum_rows(batch)
    assert torch.isfinite(m).all() and torch.isfinite(it).all()
    it.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)


# ------------------------------------------------------------------------------------------------ 6. Cosine LR, smoothing, top-K


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_cosine_lr_floor_selection_smoother_rebalanced_score_and_top_k(tmp_path: Path):
    """Verify min_lr_ratio=0.01, SelectionSmoother, rebalanced scores, and TopKCheckpointManager pruning."""
    # Cosine LR schedule with default min_lr_ratio=0.01
    assert S1.lr_scale(50, 100, 1000) == pytest.approx(0.5, abs=1e-9)
    assert S1.lr_scale(100, 100, 1000) == pytest.approx(1.0, abs=1e-9)
    assert S1.lr_scale(1000, 100, 1000) == pytest.approx(0.01, abs=1e-9)
    assert S1.lr_scale(1000, 100, 1000, min_lr_ratio=0.05) == pytest.approx(0.05, abs=1e-9)
    vals = [S1.lr_scale(s, 100, 1000, min_lr_ratio=0.01) for s in range(100, 1001, 50)]
    assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))

    # SelectionSmoother damps a single-step spike so sustained gains win
    sm = S1.SelectionSmoother(window=2)
    s1 = sm.update(0.50)  # 0.50
    s2 = sm.update(0.56)  # single spike -> 0.53 (damped from 0.56)
    s3 = sm.update(0.50)  # drops back -> 0.53
    s4 = sm.update(0.54)  # sustained -> 0.52
    s5 = sm.update(0.55)  # sustained -> 0.545 > 0.53!
    assert s1 == pytest.approx(0.50) and s2 == pytest.approx(0.53) and s5 == pytest.approx(0.545)
    assert s5 > s2
    sm2 = S1.SelectionSmoother.from_state_dict(sm.state_dict())
    assert sm2.history == sm.history and sm2.window == 2

    # Rebalanced selection_score reduces tiny C,H,O subset weight from 0.35 -> 0.15
    old_score = S3.compute_selection_score(0.50, 0.80, 0.50, weights=(0.35, 0.35, 0.30))
    new_score = S3.compute_selection_score(0.50, 0.80, 0.50)  # default (0.55, 0.15, 0.30)
    assert old_score == pytest.approx(0.605, abs=1e-6)
    assert new_score == pytest.approx(0.545, abs=1e-6)
    assert S1.compute_balanced_score(0.60, 0.50, 0.80, fallback=0.5) == pytest.approx(0.45 * 0.60 + 0.40 * 0.50 + 0.15 * 0.80, abs=1e-6)

    # TopKCheckpointManager retains top-2 and prunes evicted files
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=(), own_encoder=False)
    mgr = S1.TopKCheckpointManager(tmp_path / "topk", keep_top_k=2)
    mgr.record(net, step=100, score=0.50, meta={"step": 100})
    mgr.record(net, step=200, score=0.60, meta={"step": 200})
    mgr.record(net, step=300, score=0.55, meta={"step": 300})  # evicts step 100
    mgr.record(net, step=400, score=0.52, meta={"step": 400})  # rejected (< 0.55)
    assert [e["step"] for e in mgr.entries] == [200, 300]
    assert not (tmp_path / "topk" / "top_step_100.pt").exists()
    assert (tmp_path / "topk" / "top_step_200.pt").exists()
    assert (tmp_path / "topk" / "top_step_300.pt").exists()
    assert not (tmp_path / "topk" / "top_step_400.pt").exists()
    manifest = json.loads((tmp_path / "topk" / "top_k_checkpoints.json").read_text())
    assert [c["step"] for c in manifest["checkpoints"]] == [200, 300]


# ------------------------------------------------------------------------------------------------ 7. Non-saturating softplus gate


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_softplus_gate_step0_parity_large_x_gradient_and_roundtrip(tmp_path: Path):
    """gate_type='softplus' matches release GLACIER bit-for-bit at step 0, avoids saturation at large x, and round-trips strictly."""
    # Direct autograd comparison at large x=5.0 and x=8.0
    for xv in (5.0, 8.0):
        xt = torch.tensor([xv], requires_grad=True)
        T.apply_nonneg_gate(xt, "tanh").sum().backward()
        xs = torch.tensor([xv], requires_grad=True)
        T.apply_nonneg_gate(xs, "softplus").sum().backward()
        assert float(xt.grad.item()) < 0.005, f"expected tanh saturation at x={xv}"
        assert float(xs.grad.item()) > 0.99, f"expected non-vanishing softplus grad > 0.1 at x={xv}, got {xs.grad.item()}"

    # Exact 0 at x<=0 + right subgradient recovery
    x0 = torch.tensor([-0.1, 0.0], requires_grad=True)
    y0 = T.apply_nonneg_gate(x0, "softplus")
    assert y0[0].item() == 0.0 and y0[1].item() == 0.0
    (-y0).sum().backward()
    assert x0.grad[0].item() == pytest.approx(-0.5) and x0.grad[1].item() == pytest.approx(-0.5)

    # Step-0 bit-exact parity with release GLACIER + strict=True save/load round-trip
    torch.set_num_threads(2)
    ref = G.load(G.CHECKPOINT, threads=2)
    sp_net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True, gate_type="softplus")
    s_ref = G.simulate(ref, [ASPIRIN, QUERCETIN], 35.0, "[M+H]+", "QTOF", batch_size=2)
    s_sp = T.simulate_timstof(sp_net, [ASPIRIN, QUERCETIN], 35.0, "[M+H]+", "timsTOF", batch_size=2)
    for a, b in zip(s_ref, s_sp):
        assert np.array_equal(a.mz, b.mz)
        assert np.array_equal(a.intensity, b.intensity)

    # Open gates at large x=5.0, save, reload strictly, verify identical output & gate_type preserved
    with torch.no_grad():
        sp_net.output_ext_gate.fill_(5.0)
    ckpt_p = tmp_path / "softplus.pt"
    sp_net.save(ckpt_p, {"test": True})
    loaded = T.load_checkpoint(ckpt_p, threads=2)
    assert loaded.gate_type == "softplus"
    a2 = T.simulate_timstof(sp_net, [ASPIRIN], 35.0, "[M+H]+", "timsTOF")[0]
    b2 = T.simulate_timstof(loaded, [ASPIRIN], 35.0, "[M+H]+", "timsTOF")[0]
    assert np.array_equal(a2.mz, b2.mz) and np.array_equal(a2.intensity, b2.intensity)


# ------------------------------------------------------------------------------------------------ 8. Negative adduct-ion channels


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_adduct_ion_channels_selectivity_step0_parity_grad_flow_and_roundtrip(tmp_path: Path):
    """adduct_ion_channels=True adds HCOO- (44.998201) ONLY for formate and Cl- (34.969402) + [F+Cl]- ONLY for [M+Cl]-."""
    torch.set_num_threads(2)
    base_net = T.TrainableGLACIER.from_release(
        G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True, adduct_ion_channels=False
    )
    ion_net = T.TrainableGLACIER.from_release(
        G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True, gate_type="softplus", adduct_ion_channels=True
    )
    assert ion_net.adduct_ion_channels is True and ion_net.cl_fragment_channel is True
    assert ion_net.shifts == base_net.shifts + 2

    # 1. Step-0 bit-exact parity with adduct_ion_channels=False across all adducts
    for ad in ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+H]+"):
        s_base = T.simulate_timstof(base_net, [SALICYLIC, QUERCETIN], 35.0, ad, "timsTOF", batch_size=2)
        s_ion = T.simulate_timstof(ion_net, [SALICYLIC, QUERCETIN], 35.0, ad, "timsTOF", batch_size=2)
        for a, b in zip(s_base, s_ion):
            assert np.array_equal(a.mz, b.mz), f"step-0 mz mismatch on {ad}"
            assert np.array_equal(a.intensity, b.intensity), f"step-0 intensity mismatch on {ad}"

    # 2. Strict adduct selectivity when all new gates are opened
    with torch.no_grad():
        ion_net.adduct_ion_gate.fill_(1.0)
        ion_net.output_cl_gate.fill_(1.0)

    def _has_mz(sim, target: float, tol: float = 1e-2) -> bool:
        return len(sim.mz) > 0 and float(np.min(np.abs(sim.mz - target))) <= tol

    sim_mh = T.simulate_timstof(ion_net, [QUERCETIN], 35.0, "[M-H]-", "timsTOF")[0]
    sim_fa = T.simulate_timstof(ion_net, [QUERCETIN], 35.0, "[M+CH2O2-H]-", "timsTOF")[0]
    sim_cl = T.simulate_timstof(ion_net, [QUERCETIN], 35.0, "[M+Cl]-", "timsTOF")[0]
    sim_pos = T.simulate_timstof(ion_net, [QUERCETIN], 35.0, "[M+H]+", "timsTOF")[0]

    # HCOO- (44.998201) emits ONLY for formate [M+CH2O2-H]- / [M+CHO2]-
    assert _has_mz(sim_fa, T.FORMATE_ANION_MZ, tol=1e-4)
    assert not _has_mz(sim_mh, T.FORMATE_ANION_MZ, tol=1e-2)
    assert not _has_mz(sim_cl, T.FORMATE_ANION_MZ, tol=1e-2)
    assert not _has_mz(sim_pos, T.FORMATE_ANION_MZ, tol=1e-2)

    # Cl- (34.969402) emits ONLY for [M+Cl]-
    assert _has_mz(sim_cl, T.CHLORIDE_ANION_MZ, tol=1e-4)
    assert not _has_mz(sim_mh, T.CHLORIDE_ANION_MZ, tol=1e-2)
    assert not _has_mz(sim_fa, T.CHLORIDE_ANION_MZ, tol=1e-2)
    assert not _has_mz(sim_pos, T.CHLORIDE_ANION_MZ, tol=1e-2)

    # Chloride-retaining [F+Cl]- intact peak (Quercetin M=302.042653 + 34.969402 = 337.012055) emits ONLY for [M+Cl]-
    q_m_cl = 302.042653 + T.CHLORIDE_ANION_MZ
    assert _has_mz(sim_cl, q_m_cl, tol=1e-2)
    assert not _has_mz(sim_mh, q_m_cl, tol=1e-2)
    assert not _has_mz(sim_fa, q_m_cl, tol=1e-2)

    # 3. Strict save/load round-trip with open gates
    ckpt_p = tmp_path / "neg_adduct_ions.pt"
    ion_net.save(ckpt_p, {"test": True})
    assert T.is_timstof_checkpoint(ckpt_p)
    reloaded = T.load_checkpoint(ckpt_p, threads=2)
    assert reloaded.adduct_ion_channels is True and reloaded.cl_fragment_channel is True and reloaded.gate_type == "softplus"
    for ad, ref_sim in (("[M+CH2O2-H]-", sim_fa), ("[M+Cl]-", sim_cl)):
        got = T.simulate_timstof(reloaded, [QUERCETIN], 35.0, ad, "timsTOF")[0]
        assert np.array_equal(got.mz, ref_sim.mz) and np.array_equal(got.intensity, ref_sim.intensity)

    # 4. Clean gradient flow from step-0 zero-initialized gates into HCOO-, Cl-, and [F+Cl]- heads
    train_net = T.TrainableGLACIER.from_release(
        G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True, gate_type="softplus", adduct_ion_channels=True
    )
    opt, _ = S1.make_optimizer(train_net, lr=5e-4, encoder_lr=1e-4, gate_lr=5e-2, weight_decay=1e-4)
    train_net.dropout(False)
    qf = T.features_of(gchem.normalize_smiles(QUERCETIN))
    batch = T.prepare([qf, qf], [35.0, 35.0], ["[M+CH2O2-H]-", "[M+Cl]-"], ["timsTOF", "timsTOF"])

    # Find an exclusive [F+Cl]- mass below [M-H]- (not shadowed by base/loss masses)
    base_m = train_net.valid_candidate_masses(batch, extra_losses=train_net.losses, include_adduct_ions=False)[1]
    all_m = train_net.valid_candidate_masses(batch, extra_losses=train_net.losses, include_adduct_ions=True)[1]
    excl_cl = [m for m in all_m if 50.0 < m < 300.0 and (len(base_m) == 0 or np.min(np.abs(base_m - m)) > 0.05)]
    assert len(excl_cl) > 0, "expected exclusive [F+Cl]- fragment masses below [M-H]-"

    tgt_bin = torch.zeros((2, S1.MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((2, S1.MAX_PEAKS), dtype=torch.float32)
    # Row 0 (formate): target HCOO- = 44.998201
    tgt_bin[0, 0] = int(math.floor(T.FORMATE_ANION_MZ * S1.SCALE)) + 1
    tgt_w[0, 0] = 1.0
    # Row 1 (chloride): target Cl- = 34.969402 AND exclusive [F+Cl]- mass
    tgt_bin[1, 0] = int(math.floor(T.CHLORIDE_ANION_MZ * S1.SCALE)) + 1
    tgt_bin[1, 1] = int(math.floor(excl_cl[0] * S1.SCALE)) + 1
    tgt_w[1, :2] = 1.0 / math.sqrt(2.0)
    cut_bin = torch.full((2,), int(math.floor(301.10 * S1.SCALE)) + 1, dtype=torch.long)

    m, it, vp, _ = train_net.spectrum_rows(batch)
    loss = S1.spectrum_loss(m, it, vp, cut_bin, tgt_bin, tgt_w).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert train_net.adduct_ion_gate.grad is not None
    assert float(train_net.adduct_ion_gate.grad[0].item()) < 0.0, "HCOO- gate should get negative grad to open"
    assert float(train_net.adduct_ion_gate.grad[1].item()) < 0.0, "Cl- gate should get negative grad to open"
    assert train_net.output_cl_gate.grad is not None and float(train_net.output_cl_gate.grad[0].item()) < 0.0
    opt.step()
    assert float(train_net.adduct_ion_gate[0].item()) > 0.0
    assert float(train_net.adduct_ion_gate[1].item()) > 0.0
    assert float(train_net.output_cl_gate[0].item()) > 0.0

    # Step 2 (with open gates) flows grads into adduct_ion_head and output_map_cl weights
    opt.zero_grad(set_to_none=True)
    m2, it2, vp2, _ = train_net.spectrum_rows(batch)
    S1.spectrum_loss(m2, it2, vp2, cut_bin, tgt_bin, tgt_w).mean().backward()
    assert train_net.adduct_ion_head.weight.grad is not None and float(train_net.adduct_ion_head.weight.grad.abs().max()) > 0.0
    assert train_net.output_map_cl.weight.grad is not None and float(train_net.output_map_cl.weight.grad.abs().max()) > 0.0


# ------------------------------------------------------------------------------------------------ 9. Negative prep, sampling & Gate


def test_pluskal_contaminant_filter_precursor_weight_upsampling_and_stratified_gate(tmp_path: Path):
    """Verify pluskal_ms2 173.54 filter, precursor_weight, timsTOF [M+Cl]- upsampling, and stratified Negative Gate."""
    mz = np.array([93.0346, 173.50, 173.535, 173.555, 173.58, 250.10], dtype=np.float64)
    it = np.array([0.8, 0.2, 1.0, 0.4, 0.3, 0.6], dtype=np.float64)

    # Removes ONLY 173.535 & 173.555 (within 173.54 ± 0.02) on pluskal_ms2 + [M+Cl]-
    # Because base peak (1.0 at 173.535) was removed, remaining intensities re-normalize to max 1.0!
    fmz, fit, nrem = NC.filter_pluskal_cl_contaminant(mz, it, "pluskal_ms2", "[M+Cl]-")
    assert nrem == 2
    assert np.allclose(fmz, [93.0346, 173.50, 173.58, 250.10])
    assert np.allclose(fit, [1.0, 0.25, 0.375, 0.75])
    assert float(fit.max()) == pytest.approx(1.0, abs=1e-12)

    # Leaves all other adducts and all other libraries untouched!
    for lib, ad in (
        ("pluskal_ms2", "[M-H]-"),
        ("pluskal_ms2", "[M+CH2O2-H]-"),
        ("enveda-180", "[M+Cl]-"),
        ("mona", "[M+Cl]-"),
        ("massbank_2026.03", "[M+Cl]-"),
    ):
        umz, uit, nr = NC.filter_pluskal_cl_contaminant(mz, it, lib, ad)
        assert nr == 0 and np.array_equal(umz, mz) and np.array_equal(uit, it)

    # Precursor downweighting
    pmz_t = np.array([93.0, 120.0, 180.0], dtype=np.float64)
    pit_t = np.array([0.1, 0.1, 1.0], dtype=np.float64)
    w1 = NC.weight_target_peaks(pmz_t, pit_t, term_cut=178.5, precursor_weight=1.0)
    w025 = NC.weight_target_peaks(pmz_t, pit_t, term_cut=178.5, precursor_weight=0.25)
    assert np.linalg.norm(w1) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(w025) == pytest.approx(1.0, abs=1e-6)
    assert w025[2] < w1[2] and w025[0] > w1[0]
    # Precursor-only spectrum stays normalized (does not collapse to 0)
    w_only = NC.weight_target_peaks(np.array([180.0]), np.array([1.0]), term_cut=178.5, precursor_weight=0.0)
    assert float(w_only[0]) == pytest.approx(1.0, abs=1e-6)

    # timsTOF [M+Cl]- upsampling (realistic mix: 5 [M-H]- vs 1 [M+Cl]- in enveda-180, plus Orbitrap rows)
    df_draw = pd.DataFrame([
        *[{"molecule_key": f"MH{i}", "cho_only": False, "heavy_atoms": 20, "ingest_lib": "enveda-180", "adduct": "[M-H]-", "instrument_class": "timsTOF"} for i in range(5)],
        {"molecule_key": "TCL", "cho_only": False, "heavy_atoms": 20, "ingest_lib": "enveda-180", "adduct": "[M+Cl]-", "instrument_class": "timsTOF"},
        {"molecule_key": "OCL", "cho_only": False, "heavy_atoms": 20, "ingest_lib": "mona", "adduct": "[M+Cl]-", "instrument_class": "Orbitrap"},
        {"molecule_key": "OMH", "cho_only": False, "heavy_atoms": 20, "ingest_lib": "mona", "adduct": "[M-H]-", "instrument_class": "Orbitrap"},
    ])
    p_base = S1N.compute_neg_draw_weights(df_draw, timstof_cl_weight=1.0)
    p_up = S1N.compute_neg_draw_weights(df_draw, timstof_cl_weight=4.0)
    assert p_up[5] > p_base[5] * 2.0  # timsTOF [M+Cl]- share rises > 2x
    assert (p_up[5] / p_up[0]) / (p_base[5] / p_base[0]) == pytest.approx(4.0, rel=1e-9)  # exact 4x odds ratio
    assert p_up[6] == pytest.approx(p_base[6], abs=1e-9)  # Orbitrap [M+Cl]- unaffected!

    # Stratified Negative Gate reporting by (adduct, instrument, collision_energy_bin, peak_count_bin) + exp(H) + rival_std
    assert ENG.collision_energy_bin(15.0) == "<=20eV"
    assert ENG.collision_energy_bin(35.0) == "21-40eV"
    assert ENG.collision_energy_bin(60.0) == "41-60eV"
    assert ENG.collision_energy_bin(80.0) == ">60eV"
    assert ENG.collision_energy_bin(35.0, is_merged=True) == "merged"
    assert ENG.peak_count_bin(2) == "1-3"
    assert ENG.peak_count_bin(8) == "4-10"
    assert ENG.peak_count_bin(18) == "11-25"
    assert ENG.peak_count_bin(40) == ">25"

    mols = pd.DataFrame([
        {"gate_mol_id": "g0", "molecule_key": "K0", "nearest_train_tanimoto": 0.3, "cho_only": True, "is_glycoside": False},
        {"gate_mol_id": "g1", "molecule_key": "K1", "nearest_train_tanimoto": 0.6, "cho_only": False, "is_glycoside": False},
    ])
    b_dir, c_dir = tmp_path / "base", tmp_path / "cand"
    b_dir.mkdir()
    c_dir.mkdir()
    for d, boost, eh, rstd in ((b_dir, 0.0, 8.0, 0.05), (c_dir, 0.15, 10.5, 0.11)):
        pd.DataFrame([
            {
                "gate_mol_id": "g0", "group": "neg_enveda", "spectrum_id": "s0", "adduct": "[M+Cl]-",
                "eval_setting": "own_energy", "instrument_used": "timsTOF", "instrument_raw": "timsTOF",
                "collision_energy": 40.0, "is_merged_energy": False, "measured_n_peaks_term": 7,
                "sim_exp_h": eh, "cos_term": 0.4 + boost, "cos_full": 0.45 + boost,
                "cov_fwd_term": 0.5, "cov_rev_term": 0.5, "cov_fwd_full": 0.5, "cov_rev_full": 0.5,
            },
            {
                "gate_mol_id": "g1", "group": "neg_enveda", "spectrum_id": "s1", "adduct": "[M+CH2O2-H]-",
                "eval_setting": "own_energy", "instrument_used": "Orbitrap", "instrument_raw": "Orbitrap",
                "collision_energy": 60.0, "is_merged_energy": False, "measured_n_peaks_term": 15,
                "sim_exp_h": eh + 1.0, "cos_term": 0.5 + boost, "cos_full": 0.55 + boost,
                "cov_fwd_term": 0.6, "cov_rev_term": 0.6, "cov_fwd_full": 0.6, "cov_rev_full": 0.6,
            },
        ]).to_parquet(d / "scores_spectra.parquet", index=False)
        pd.DataFrame([
            {
                "gate_mol_id": "g0", "group": "neg_enveda", "adduct": "[M+Cl]-", "eval_setting": "own_energy",
                "rival_set": "hard", "n_rivals": 10, "ans_cos_term": 0.4 + boost, "ans_cos_full": 0.45 + boost,
                "mean_rival_cos_term": 0.3, "mean_rival_cos_full": 0.3,
                "rival_std_term": rstd, "rival_std_full": rstd, "sim_exp_h": eh,
                "win_rate_term": 0.7 + boost, "mrr25_term": 0.5 + boost,
                "win_rate_full": 0.7 + boost, "mrr25_full": 0.5 + boost,
            }
        ]).to_parquet(d / "scores_molecules.parquet", index=False)

    paired = ENG.evaluate_paired(mols, b_dir, c_dir)
    joint = paired["stratified"]["by_adduct_instrument_energy_peaks"]["neg_enveda::own_energy"]
    assert "[M+Cl]-|timsTOF|21-40eV|4-10" in joint
    assert "[M+CH2O2-H]-|Orbitrap|41-60eV|11-25" in joint
    assert joint["[M+Cl]-|timsTOF|21-40eV|4-10"]["cos_term"]["diff"] == pytest.approx(0.15, abs=1e-6)
    assert joint["[M+Cl]-|timsTOF|21-40eV|4-10"]["exp_h"]["diff"] == pytest.approx(2.5, abs=1e-6)
    sep_joint = paired["stratified"]["separation_by_adduct_instrument_energy_peaks"]["neg_enveda::own_energy::hard"]
    assert sep_joint["[M+Cl]-|timsTOF|21-40eV|4-10"]["rival_std_term"]["diff"] == pytest.approx(0.06, abs=1e-6)
    md = ENG.render_paired_md("Test", paired, None, None, None, None)
    assert "Stratified Closeness" in md and "[M+Cl]-|timsTOF|21-40eV|4-10" in md


# ------------------------------------------------------------------------------------------------ 10. Installed checkpoints parity


@pytest.mark.slow
@pytest.mark.skipif(
    not (S3_ARM3_CKPT.exists() and S2_NEG_CKPT.exists() and G.CHECKPOINT.exists()),
    reason="Installed s3_arm3.pt, s2_neg.pt, or glacier_msg.ckpt not found",
)
def test_backward_compatibility_installed_s3_arm3_s2_neg_and_release_strict_and_bit_identical(tmp_path: Path):
    """Actual installed s3_arm3.pt, s2_neg.pt, and glacier_msg.ckpt load strictly and match exact pre-fix outputs bit-for-bit."""
    torch.set_num_threads(2)
    smis = [ASPIRIN, QUERCETIN]

    def _digest(sim) -> str:
        return hashlib.sha256(sim.mz.tobytes() + sim.intensity.tobytes()).hexdigest()[:16]

    # 1. s3_arm3.pt
    m_pos = T.load_checkpoint(S3_ARM3_CKPT, threads=2)
    assert m_pos.gate_type == "tanh" and m_pos.adduct_ion_channels is False and m_pos.cl_fragment_channel is False
    s_pos = T.simulate_timstof(m_pos, smis, 35.0, "[M+H]+", "timsTOF", batch_size=2)
    assert [_digest(s) for s in s_pos] == ["26d87ec64b149dc2", "b0835364eddb7adf"]

    # 2. s2_neg.pt across [M-H]-, [M+CH2O2-H]-, and [M+Cl]-
    m_neg = T.load_checkpoint(S2_NEG_CKPT, threads=2)
    assert m_neg.gate_type == "tanh" and m_neg.adduct_ion_channels is False and m_neg.cl_fragment_channel is False
    expected_neg = {
        "[M-H]-": ["8cd71a2032f49837", "35658578d8f9d72c"],
        "[M+CH2O2-H]-": ["44713b63b6c853b2", "54118a7436b896b4"],
        "[M+Cl]-": ["9deadc2159dbcb42", "4d535e56a3ae799f"],
    }
    for ad, hashes in expected_neg.items():
        s_neg = T.simulate_timstof(m_neg, smis, 35.0, ad, "timsTOF", batch_size=2)
        assert [_digest(s) for s in s_neg] == hashes, f"s2_neg bit-identity regression on {ad}"

    # 3. Release glacier_msg.ckpt bit-identical to archived CheckpointGLACIER
    ref = G.load(G.CHECKPOINT, threads=2)
    pub = T.load_checkpoint(G.CHECKPOINT, threads=2)
    assert pub.gate_type == "tanh" and pub.adduct_ion_channels is False
    s_ref = G.simulate(ref, smis, 35.0, "[M+H]+", "QTOF", batch_size=2)
    s_pub = T.simulate_timstof(pub, smis, 35.0, "[M+H]+", "QTOF", batch_size=2)
    for a, b in zip(s_ref, s_pub):
        assert np.array_equal(a.mz, b.mz) and np.array_equal(a.intensity, b.intensity)


# ------------------------------------------------------------------------------------------------ 11. Stage 3 CLI observability smoke


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage3_cli_observability_smoke(tmp_path: Path):
    """Run 2 steps of stage3_train.py on CPU and verify all observability fields in log.jsonl and top-K retention."""
    init_p = tmp_path / "init_s2.pt"
    T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True).save(init_p)

    # Synthetic table + rival store for C6H12O2 isomers
    isomers = ["CCCCCC(=O)O", "CCCC(C)C(=O)O", "CCC(CC)C(=O)O", "CC(C)CCC(=O)O"]
    gs_list = [gchem.normalize_smiles(s) for s in isomers]
    tdir = tmp_path / "table"
    rdir = tmp_path / "rivals"
    tdir.mkdir()
    rdir.mkdir()
    rows, mz_parts, it_parts, offs = [], [], [], [0]
    for i, gs in enumerate(gs_list):
        mz = np.array([57.07, 73.03, 99.08, 117.09], dtype=np.float64)
        it = np.array([0.5, 1.0, 0.7, 0.3], dtype=np.float32)
        mz_parts.append(mz)
        it_parts.append(it)
        offs.append(offs[-1] + len(mz))
        rows.append({
            "observation_key": f"obs_{i}", "ingest_lib": "enveda-180" if i % 2 == 0 else "mona",
            "molecule_key": f"MKEY{i:010d}", "inchikey14": f"MKEY{i:010d}",
            "glacier_smiles": gs, "glacier_formula": gchem.form_from_smi(gs),
            "instrument_class": "timsTOF" if i % 2 == 0 else "Orbitrap",
            "energy": [20.0, 40.0, 60.0, 35.0][i], "precursor_mz": 117.091,
            "heavy_atoms": 8, "cho_only": True, "is_glycoside": False,
            "in_massspecgym": False, "n_peaks_full": 4, "n_peaks_frag": 3,
            "split": "val" if i == 3 else "train", "fold": -1 if i == 3 else i,
        })
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), tdir / "spectra.parquet")
    np.save(tdir / "peaks_mz.npy", np.concatenate(mz_parts))
    np.save(tdir / "peaks_it.npy", np.concatenate(it_parts))
    np.save(tdir / "offsets.npy", np.array(offs, dtype=np.int64))

    pool_df = pd.DataFrame([{"rival_id": i, "glacier_smiles": gs, "heavy_atoms": 8} for i, gs in enumerate(gs_list)])
    tr_riv = pd.DataFrame([
        {"molecule_key": f"MKEY{i:010d}", "rival_id": j, "is_hard": True}
        for i in range(3) for j in range(4) if j != i
    ])
    va_riv = pd.DataFrame([
        {"molecule_key": "MKEY0000000003", "rival_id": j, "rank": j + 1, "tanimoto": 0.6}
        for j in range(3)
    ])
    pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), rdir / "rival_pool.parquet")
    pq.write_table(pa.Table.from_pandas(tr_riv, preserve_index=False), rdir / "train_rivals.parquet")
    pq.write_table(pa.Table.from_pandas(va_riv, preserve_index=False), rdir / "val_rivals.parquet")
    (rdir / "mine_record.json").write_text(json.dumps({"zero_leakage_audit": {"overlap": 0}}))

    out_root = tmp_path / "s3_runs"
    rr = subprocess.run(
        [
            sys.executable, "-I", str(S3_SCRIPTS / "stage3_train.py"),
            "--name", "s3smoke", "--table", str(tdir), "--rivals", str(rdir),
            "--out-root", str(out_root), "--init", str(init_p),
            "--steps", "2", "--batch-groups", "2", "--grad-accum", "1",
            "--num-rivals", "2", "--hard-rivals", "2",
            "--anchor-eval-mode", "--energy-dropout-mode", "off",
            "--workers", "0", "--threads", "2", "--eval-every", "2", "--log-every", "1",
            "--warmup", "1", "--keep-top-k", "2", "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert rr.returncode == 0, f"stage3_train.py failed:\n{rr.stderr[-2500:]}"
    log_lines = [json.loads(line) for line in (out_root / "s3smoke" / "log.jsonl").read_text().splitlines() if line.strip()]
    step0 = log_lines[0]
    assert "bucket_weights" in step0 and "exp_h_by_energy" in step0["val"]
    train_recs = [r for r in log_lines if "grad_norm_rank" in r]
    assert len(train_recs) >= 2
    rec1 = train_recs[0]
    for key in (
        "grad_norm_rank", "grad_norm_recon", "grad_norm_anchor",
        "grad_norm_inten_root_module", "grad_norm_inten_decoder", "grad_norm_gate",
        "clip_rate", "exp_h_by_energy", "rival_std",
    ):
        assert key in rec1, f"missing observability field {key!r} in log.jsonl"
    # At step 1 (before first step update), step-0 eval-mode anchor must be exact 0.0!
    assert rec1["anchor_pos"] == 0.0 and rec1["anchor_neg"] == 0.0


# ------------------------------------------------------------------------------------------------ 12. Audit regression tests


def test_stage3_preset_cli_precedence_explicit_flags_win():
    """Regression H1: explicit CLI flags MUST win over --preset legacy_v1 and --preset v2_balanced regardless of flag order."""
    base = ["--name", "r", "--table", "/tmp/t", "--rivals", "/tmp/r", "--init", "/tmp/i.pt"]

    # Preset defaults alone
    a_leg = S3.parse_stage3_args([*base, "--preset", "legacy_v1"])
    assert a_leg.tau == pytest.approx(0.05)
    assert a_leg.lambda_rank == pytest.approx(1.0)
    assert a_leg.energy_dropout_mode == "legacy_35"
    assert a_leg.scale_microbatch_loss is False
    assert a_leg.anchor_eval_mode is False
    assert a_leg.selection_smooth_window == 1
    assert a_leg.selection_weights == [0.35, 0.35, 0.30]

    a_v2 = S3.parse_stage3_args([*base, "--preset", "v2_balanced"])
    assert a_v2.tau == pytest.approx(0.12)
    assert a_v2.anchor_eval_mode is True
    assert a_v2.scale_microbatch_loss is True

    # Explicit overrides AFTER --preset legacy_v1 MUST win
    a_ov1 = S3.parse_stage3_args([
        *base, "--preset", "legacy_v1", "--tau", "0.10", "--lambda-rank", "0.75",
        "--energy-dropout-mode", "unknown_token", "--scale-microbatch-loss",
        "--anchor-eval-mode", "--min-lr-ratio", "0.02", "--selection-smooth-window", "3",
        "--selection-weights", "0.6", "0.2", "0.2",
    ])
    assert a_ov1.tau == pytest.approx(0.10)
    assert a_ov1.lambda_rank == pytest.approx(0.75)
    assert a_ov1.energy_dropout_mode == "unknown_token"
    assert a_ov1.scale_microbatch_loss is True
    assert a_ov1.anchor_eval_mode is True
    assert a_ov1.min_lr_ratio == pytest.approx(0.02)
    assert a_ov1.selection_smooth_window == 3
    assert a_ov1.selection_weights == [0.6, 0.2, 0.2]
    # Unspecified flags still inherit legacy_v1 preset
    assert a_ov1.lambda_anchor == pytest.approx(0.25)

    # Explicit overrides BEFORE --preset v2_balanced (including --no-anchor-eval-mode / --no-scale-microbatch-loss) MUST win
    a_ov2 = S3.parse_stage3_args([
        *base, "--tau", "0.08", "--no-anchor-eval-mode", "--no-scale-microbatch-loss", "--preset", "v2_balanced",
    ])
    assert a_ov2.tau == pytest.approx(0.08)
    assert a_ov2.anchor_eval_mode is False
    assert a_ov2.scale_microbatch_loss is False
    assert a_ov2.lambda_rank == pytest.approx(0.5)


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_selection_smoother_nan_sentinel_and_topk_edge_cases(tmp_path: Path):
    """Regression H2 & M3: NaN/-1e9 sentinels never poison SelectionSmoother history or TopK; TopK handles ties, shrink, and safe unlink."""
    # NaN and -1e9 sentinels must NOT enter history or poison subsequent valid updates
    sm = S1.SelectionSmoother(window=2)
    assert sm.update(0.50) == pytest.approx(0.50)
    assert math.isnan(sm.update(float("nan")))
    assert math.isnan(sm.update(-1e9))
    assert math.isnan(sm.update(None))
    assert sm.history == [0.50]
    assert sm.update(0.60) == pytest.approx(0.55)
    # Restoring polluted state_dict strips sentinels
    sm_clean = S1.SelectionSmoother.from_state_dict({"window": 2, "history": [0.50, -1e9, float("nan"), 0.60]})
    assert sm_clean.history == [0.50, 0.60]

    # TopK rejects NaN / -1e9 / keep_top_k=0
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=(), own_encoder=False)
    d_zero = tmp_path / "topk0"
    mgr0 = S1.TopKCheckpointManager(d_zero, keep_top_k=0)
    assert mgr0.record(net, 10, 0.9, {"step": 10}) is None

    d_top = tmp_path / "topk_edge"
    d_top.mkdir()
    # Sentinel files that must NEVER be unlinked even if referenced in corrupted entries
    (d_top / "best.pt").write_bytes(b"sentinel-best")
    (d_top / "last.pt").write_bytes(b"sentinel-last")
    mgr = S1.TopKCheckpointManager(d_top, keep_top_k=2)
    assert mgr.record(net, 10, float("nan"), {"step": 10}) is None
    assert mgr.record(net, 20, -1e9, {"step": 20}) is None
    assert mgr.entries == []

    # Tie-breaking favors higher step consistently with sort order
    assert mgr.record(net, 100, 0.50, {"step": 100}) is not None
    assert mgr.record(net, 200, 0.60, {"step": 200}) is not None
    p_tie = mgr.record(net, 300, 0.50, {"step": 300})
    assert p_tie is not None and p_tie.exists()
    assert [e["step"] for e in mgr.entries] == [200, 300]
    assert not (d_top / "top_step_100.pt").exists()

    # Over-capacity entries (len > keep_top_k): a mid-score that does not beat kth must return None and NOT leave/delete a file
    mgr_over = S1.TopKCheckpointManager(
        d_top,
        keep_top_k=2,
        entries=[
            {"step": 1, "score": 0.90, "path": "top_step_1.pt"},
            {"step": 2, "score": 0.80, "path": "top_step_2.pt"},
            {"step": 3, "score": 0.10, "path": "best.pt"},  # corrupted entry pointing at best.pt
        ],
    )
    assert mgr_over.record(net, 4, 0.50, {"step": 4}) is None
    assert not (d_top / "top_step_4.pt").exists()
    # Even when a new high score triggers eviction of corrupted entry pointing to best.pt, best.pt is preserved!
    p_hi = mgr_over.record(net, 5, 0.95, {"step": 5})
    assert p_hi is not None and p_hi.exists()
    assert (d_top / "best.pt").exists() and (d_top / "last.pt").exists()


def test_neg_gate_legacy_parquets_empty_rivals_nan_meta_and_pooled_strata(tmp_path: Path):
    """Regression H3: evaluate_neg_gate handles legacy parquets, empty scores_molecules, NaN meta, and own_single_pooled."""
    mols = pd.DataFrame([
        {"gate_mol_id": "g0", "molecule_key": "K0", "nearest_train_tanimoto": 0.3, "cho_only": True, "is_glycoside": False},
        {"gate_mol_id": "g1", "molecule_key": "K1", "nearest_train_tanimoto": 0.6, "cho_only": False, "is_glycoside": False},
    ])
    # Legacy spectra_meta_df with NaN energies/peaks and multi-energy list (without is_merged column)
    meta_df = pd.DataFrame([
        {"spectrum_id": "s0", "instrument_class": "timsTOF", "energies": [20.0, 40.0, 60.0], "adduct": "[M+Cl]-", "precursor_mz": 200.0, "ms2_mzs": float("nan"), "ms2_normalized_intensities": float("nan")},
        {"spectrum_id": "s1", "instrument_class": "Orbitrap", "energies": float("nan"), "adduct": "[M-H]-", "precursor_mz": 200.0, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
    ])

    # 1. Legacy base (no instrument_raw/energy/peaks/exp_h, empty scores_molecules) + new cand (with full cols & empty scores_molecules)
    b_dir, c_dir = tmp_path / "leg_base", tmp_path / "new_cand"
    b_dir.mkdir()
    c_dir.mkdir()
    pd.DataFrame([
        {"gate_mol_id": "g0", "group": "neg_enveda", "spectrum_id": "s0", "adduct": "[M+Cl]-", "eval_setting": "own_energy", "instrument_used": "QTOF", "cos_term": 0.3, "cos_full": 0.35, "cov_fwd_term": 0.4, "cov_rev_term": 0.4, "cov_fwd_full": 0.4, "cov_rev_full": 0.4},
        {"gate_mol_id": "g1", "group": "neg_enveda", "spectrum_id": "s1", "adduct": "[M-H]-", "eval_setting": "own_energy", "instrument_used": "Orbitrap", "cos_term": 0.4, "cos_full": 0.45, "cov_fwd_term": 0.5, "cov_rev_term": 0.5, "cov_fwd_full": 0.5, "cov_rev_full": 0.5},
    ]).to_parquet(b_dir / "scores_spectra.parquet", index=False)
    pd.DataFrame().to_parquet(b_dir / "scores_molecules.parquet", index=False)

    pd.DataFrame([
        {"gate_mol_id": "g0", "group": "neg_enveda", "spectrum_id": "s0", "adduct": "[M+Cl]-", "eval_setting": "own_energy", "instrument_used": "timsTOF", "instrument_raw": "timsTOF", "collision_energy": 40.0, "is_merged_energy": False, "measured_n_peaks_term": 6, "sim_exp_h": 9.0, "cos_term": 0.5, "cos_full": 0.55, "cov_fwd_term": 0.6, "cov_rev_term": 0.6, "cov_fwd_full": 0.6, "cov_rev_full": 0.6},
        {"gate_mol_id": "g1", "group": "neg_enveda", "spectrum_id": "s1", "adduct": "[M-H]-", "eval_setting": "own_energy", "instrument_used": "Orbitrap", "instrument_raw": "Orbitrap", "collision_energy": 20.0, "is_merged_energy": False, "measured_n_peaks_term": 2, "sim_exp_h": 7.0, "cos_term": 0.5, "cos_full": 0.55, "cov_fwd_term": 0.6, "cov_rev_term": 0.6, "cov_fwd_full": 0.6, "cov_rev_full": 0.6},
    ]).to_parquet(c_dir / "scores_spectra.parquet", index=False)
    pd.DataFrame().to_parquet(c_dir / "scores_molecules.parquet", index=False)

    # Single eval on legacy parquet with NaN meta_df succeeds without crashing and infers merged energy
    single_leg = ENG.evaluate_single(mols, b_dir, spectra_meta_df=meta_df)
    assert single_leg["separation"] == {}
    assert "[M+Cl]-|timsTOF|merged|0" in single_leg["stratified"]["by_adduct_instrument_energy_peaks"]["neg_enveda::own_energy"]

    # Paired eval (legacy base vs new cand, NO spectra_meta_df) coalesces candidate's true timsTOF/energy/peaks metadata!
    paired_leg = ENG.evaluate_paired(mols, b_dir, c_dir, spectra_meta_df=None)
    assert paired_leg["separation"] == {}
    joint = paired_leg["stratified"]["by_adduct_instrument_energy_peaks"]["neg_enveda::own_energy"]
    assert "[M+Cl]-|timsTOF|21-40eV|4-10" in joint
    assert joint["[M+Cl]-|timsTOF|21-40eV|4-10"]["cos_term"]["diff"] == pytest.approx(0.2, abs=1e-6)

    # 2. neg_group_a own_single_pooled retains stratified separation entries instead of being dropped by NaN groupby
    ga_dir = tmp_path / "ga_pooled"
    ga_dir.mkdir()
    pd.DataFrame([
        {"gate_mol_id": "g0", "group": "neg_group_a", "spectrum_id": "s20", "adduct": "[M-H]-", "eval_setting": "own_20eV", "instrument_used": "timsTOF", "instrument_raw": "timsTOF", "collision_energy": 20.0, "is_merged_energy": False, "measured_n_peaks_term": 5, "sim_exp_h": 8.0, "cos_term": 0.5, "cos_full": 0.5, "cov_fwd_term": 0.5, "cov_rev_term": 0.5, "cov_fwd_full": 0.5, "cov_rev_full": 0.5},
        {"gate_mol_id": "g0", "group": "neg_group_a", "spectrum_id": "s40", "adduct": "[M-H]-", "eval_setting": "own_40eV", "instrument_used": "timsTOF", "instrument_raw": "timsTOF", "collision_energy": 40.0, "is_merged_energy": False, "measured_n_peaks_term": 5, "sim_exp_h": 9.0, "cos_term": 0.6, "cos_full": 0.6, "cov_fwd_term": 0.6, "cov_rev_term": 0.6, "cov_fwd_full": 0.6, "cov_rev_full": 0.6},
    ]).to_parquet(ga_dir / "scores_spectra.parquet", index=False)
    pd.DataFrame([
        {"gate_mol_id": "g0", "group": "neg_group_a", "adduct": "[M-H]-", "eval_setting": "own_20eV", "rival_set": "hard", "n_rivals": 5, "ans_cos_term": 0.5, "ans_cos_full": 0.5, "mean_rival_cos_term": 0.3, "mean_rival_cos_full": 0.3, "rival_std_term": 0.08, "rival_std_full": 0.08, "sim_exp_h": 8.0, "win_rate_term": 0.7, "mrr25_term": 0.5, "win_rate_full": 0.7, "mrr25_full": 0.5},
        {"gate_mol_id": "g0", "group": "neg_group_a", "adduct": "[M-H]-", "eval_setting": "own_40eV", "rival_set": "hard", "n_rivals": 5, "ans_cos_term": 0.6, "ans_cos_full": 0.6, "mean_rival_cos_term": 0.3, "mean_rival_cos_full": 0.3, "rival_std_term": 0.10, "rival_std_full": 0.10, "sim_exp_h": 9.0, "win_rate_term": 0.8, "mrr25_term": 0.6, "win_rate_full": 0.8, "mrr25_full": 0.6},
    ]).to_parquet(ga_dir / "scores_molecules.parquet", index=False)
    single_ga = ENG.evaluate_single(mols, ga_dir)
    assert "neg_group_a::own_single_pooled::hard" in single_ga["stratified"]["separation_by_adduct_instrument_energy_peaks"]


def test_pluskal_filter_edge_cases_and_helper_input_validation():
    """Regression M1 & M4: contaminant boundary/empty/None/non-base, weight_target_peaks, lr_scale, microbatch_loss_scale, batch_exp_entropy."""
    # Exact boundary 173.56 (IEEE-754 173.56 - 173.54 > 0.02!) and 173.52 must both be stripped
    bmz, bit, nrem = NC.filter_pluskal_cl_contaminant(
        [173.52, 173.56, 200.0], [0.4, 0.3, 1.0], "pluskal_ms2", "[M+Cl]-"
    )
    assert nrem == 2 and np.allclose(bmz, [200.0]) and np.allclose(bit, [1.0])

    # Non-base-peak removal does NOT rescale other intensities
    nb_mz, nb_it, nb_rem = NC.filter_pluskal_cl_contaminant(
        [93.0, 173.54, 200.0], [1.0, 0.3, 0.5], "pluskal_ms2", "[M+Cl]-"
    )
    assert nb_rem == 1 and np.allclose(nb_mz, [93.0, 200.0]) and np.allclose(nb_it, [1.0, 0.5])

    # Empty-after-filter and None inputs do not crash or produce NaN
    emz, eit, erem = NC.filter_pluskal_cl_contaminant([173.54], [1.0], "pluskal_ms2", "[M+Cl]-")
    assert erem == 1 and len(emz) == 0 and len(eit) == 0
    nmz, nit, nrem0 = NC.filter_pluskal_cl_contaminant(None, None, "pluskal_ms2", "[M+Cl]-")
    assert nrem0 == 0 and len(nmz) == 0 and len(nit) == 0

    # weight_target_peaks: non-mutation, NaN/inf rejection, precursor-only with zero-intensity fragment stays normalized
    mz_in = np.array([90.0, 180.0], dtype=np.float64)
    it_in = np.array([0.0, 1.0], dtype=np.float64)
    mz_copy, it_copy = mz_in.copy(), it_in.copy()
    w_zero_frag = NC.weight_target_peaks(mz_in, it_in, term_cut=178.5, precursor_weight=0.0)
    assert np.array_equal(mz_in, mz_copy) and np.array_equal(it_in, it_copy)
    assert np.allclose(w_zero_frag, [0.0, 1.0])
    with pytest.raises(ValueError):
        NC.weight_target_peaks(mz_in, it_in, 178.5, precursor_weight=float("nan"))
    with pytest.raises(ValueError):
        NC.weight_target_peaks(mz_in, it_in, 178.5, precursor_weight=float("inf"))

    # microbatch_loss_scale & lr_scale & selection weights edge cases
    assert S1.microbatch_loss_scale(0, 32) == 0.0
    with pytest.raises(ValueError):
        S1.microbatch_loss_scale(4, 0)
    with pytest.raises(ValueError):
        S1.microbatch_loss_scale(4, 32, grad_accum=0)
    assert S1.lr_scale(0, 0, 1000) == pytest.approx(1.0)
    assert S1.lr_scale(-5, 100, 1000) == pytest.approx(0.0)
    assert S1.lr_scale(50, 100, 50) == pytest.approx(0.5)
    assert S1.lr_scale(1500, 100, 1000) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        S1.compute_balanced_score(0.5, 0.5, 0.5, 0.5, weights=(0.5, float("nan"), 0.5))
    with pytest.raises(ValueError):
        S3.compute_selection_score(0.5, 0.5, 0.5, weights=(0.5, float("inf"), 0.5))
    with pytest.raises(ValueError):
        S3.resolve_query_energy(35.0, "unknown_token", 1.5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        S1N.compute_neg_draw_weights(
            pd.DataFrame([{"molecule_key": "A", "cho_only": False, "heavy_atoms": 20, "ingest_lib": "mona", "adduct": "[M+Cl]-", "instrument_class": "timsTOF"}]),
            timstof_cl_weight=-1.0,
        )

    # batch_exp_entropy: tiny positive values (<1e-12) still normalize accurately, masked NaNs never leak
    tiny = torch.tensor([[1e-15, 1e-15, float("nan")], [0.5, 0.5, float("inf")]], dtype=torch.float32)
    vpos = torch.tensor([[True, True, False], [True, True, False]])
    eh = S3.batch_exp_entropy(tiny, vpos)
    assert torch.isfinite(eh).all()
    assert float(eh[0].item()) == pytest.approx(2.0, abs=1e-4)
    assert float(eh[1].item()) == pytest.approx(2.0, abs=1e-4)

    # _NonnegSoftplus fp16/bf16/fp32/fp64 overflow safety & accuracy
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        x = torch.tensor([-50.0, 0.0, 1e-3, 12.0, 25.0, 100.0], dtype=dt, requires_grad=True)
        y = T.apply_nonneg_gate(x, "softplus")
        assert torch.isfinite(y).all()
        assert y[0].item() == 0.0 and y[1].item() == 0.0 and y[2].item() > 0.0
        y.sum().backward()
        assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage2_anchor_eval_mode_skips_dag_sync_and_restores_mixed_submodule_modes(monkeypatch):
    """Regression M2: Stage 2 anchor_eval_mode skips redundant breakpoints_to_patterns sync and preserves exact submodule train/eval flags."""
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O",), own_encoder=True)
    teacher = S2.FrozenFragmentTeacher(net)
    S2.make_stage2_optimizer(net, 1e-5, 3e-5, 1e-5, 3e-5, 2e-3, 1e-4, freeze_frag_encoder=True)
    # Mixed training state: root_module eval (frozen), fragment_decoder train, inten_root_module eval, inten_decoder train
    net.root_module.eval()
    net.fragment_decoder.train()
    net.inten_root_module.eval()
    net.inten_decoder.train()

    smis = [gchem.normalize_smiles(s) for s in ("CCCCCC(=O)O", "CCCC(C)C(=O)O")]
    batch = T.prepare([T.features_of(s) for s in smis], [35.0, 35.0], ["[M+H]+", "[M+H]+"], ["timsTOF", "timsTOF"], net.inten_instruments)
    prop = net.proposals_with_logits(batch)
    tgts = [
        {"cards": torch.tensor([0], dtype=torch.long), "masks": torch.zeros((1, int(batch["num_atoms"][i].item()))), "weights": torch.tensor([1.0])}
        for i in range(2)
    ]

    # Fail loudly if compute_stage2_frag_loss calls breakpoints_to_patterns during anchor_eval_mode!
    def _forbid(*args, **kwargs):
        raise AssertionError("compute_stage2_frag_loss must not invoke breakpoints_to_patterns")

    monkeypatch.setattr(net, "breakpoints_to_patterns", _forbid)
    _, parts = S2.compute_stage2_frag_loss(net, batch, prop, tgts, teacher, distill_weight=0.25, anchor_eval_mode=True)
    assert parts["frag_distill"] < 1e-7
    assert not net.root_module.training and net.fragment_decoder.training
    assert not net.inten_root_module.training and net.inten_decoder.training

    # Stage 3 anchor_eval_mode also preserves exact mixed submodule train/eval flags
    anchor = copy.deepcopy(net).eval().requires_grad_(False)
    _, inten_t, vp_t, _ = net.spectrum_rows(batch, prop=prop)
    S3.compute_stage3_anchor(net, anchor, batch, prop, torch.tensor([0]), inten_t, vp_t, anchor_eval_mode=True)
    assert not net.root_module.training and net.fragment_decoder.training
    assert not net.inten_root_module.training and net.inten_decoder.training

    # valid_candidate_masses(include_adduct_ions=True) on a base model includes [F+Cl]- by default
    base_neg = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=(), own_encoder=False, adduct_ion_channels=False)
    b_cl = T.prepare([T.features_of(gchem.normalize_smiles(QUERCETIN))], [35.0], ["[M+Cl]-"], ["timsTOF"])
    m_off = base_neg.valid_candidate_masses(b_cl, include_adduct_ions=False)[0]
    m_on = base_neg.valid_candidate_masses(b_cl, include_adduct_ions=True)[0]
    assert np.min(np.abs(m_on - (302.042653 + T.CHLORIDE_ANION_MZ))) < 1e-2
    assert np.min(np.abs(m_off - (302.042653 + T.CHLORIDE_ANION_MZ))) > 1.0
