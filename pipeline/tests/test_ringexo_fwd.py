"""Comprehensive unit tests for Wave 31A `RingExo-Fwd v4` (`pipeline/ringexo_fwd/`).

Fast, 100% local CPU, zero `build/` data reads, zero CASMI reads, zero network calls.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pipeline.ringexo_fwd import colab_run as CR
from pipeline.ringexo_fwd import colab_run_w31a_s15 as CR15
from pipeline.ringexo_fwd import colab_run_w31a_s2 as CRS2
from pipeline.ringexo_fwd import dataset as DS
from pipeline.ringexo_fwd import eval_stage2 as ES2
from pipeline.ringexo_fwd import featurizer as RX
from pipeline.ringexo_fwd import infer as INF
from pipeline.ringexo_fwd import loss as LOSS
from pipeline.ringexo_fwd import model as M
from pipeline.ringexo_fwd import train as TR
from pipeline.ringexo_fwd import train_s15 as TR15
from pipeline.ringexo_fwd import train_stage2 as TRS2
from pipeline.results.w31a_ringexo_fwd_v4.eval_w31a_stage1 import (
    _nested_oof_select,
    blend_multi_forward_into_glacier_slot,
    blend_variance_locked_channel,
)


def _tiny_cfg() -> M.RingExoConfig:
    return M.RingExoConfig(
        d_atom=48,
        d_bond=32,
        d_ring=32,
        d_lg=16,
        n_layers=2,
        d_atom_ff=64,
        d_bond_ff=48,
        d_film=16,
        d_frag=48,
        n_frag_layers=2,
        n_frag_heads=4,
        d_frag_ff=64,
        n_nl_freqs=8,
        dropout=0.0,
        max_frags=128,
        max_rings=8,
    )


# ----------------------------------------------------------------------------- 1. Featurizer & RingExo-416 physics


def test_featurizer_stereo_invariance_and_salts() -> None:
    pairs = [
        ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        (
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O.[Na+]",
            "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O",
        ),
    ]
    for s1, s2 in pairs:
        g1 = RX.featurize_molecule(s1)
        g2 = RX.featurize_molecule(s2)
        assert g1 is not None and g2 is not None
        assert g1.canonical_smiles == g2.canonical_smiles
        assert g1.n_frags == g2.n_frags
        # Mass-ordered ascending
        assert np.all(np.diff(g1.frag_mass) >= -1e-5)
        for fld in (
            "atom_cat", "atom_cont", "bond_u", "bond_v", "bond_cat", "bond_cont",
            "lg_src", "lg_dst", "lg_atom", "lg_cat",
            "ring_cat", "ring_cont", "ring_atom_r", "ring_atom_a", "ring_bond_r", "ring_bond_b",
            "frag_type", "frag_mask_lo", "frag_mask_hi", "frag_cut_b1", "frag_cut_b2", "frag_cut_b3",
            "frag_loss_id", "frag_n_cuts", "frag_n_ring_cuts", "frag_flags", "frag_motif_flags",
            "frag_mass", "frag_elem",
        ):
            np.testing.assert_array_equal(getattr(g1, fld), getattr(g2, fld))


def test_ringexo_416_cascades_line_graph_and_rings() -> None:
    assert RX.MAX_FRAGS == 416
    assert RX.N_LOSSES == 47
    # Isorhamnetin-di-O-glucoside (640 Da flavonoid diglycoside): MUST emit 1-exo+2-ring AND 2-exo+2-ring cascades!
    smi = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2OC2OC(CO)C(O)C(O)C2O)ccc1OC1OC(CO)C(O)C(O)C1O"
    g = RX.featurize_molecule(smi, max_frags=RX.MAX_FRAGS)
    assert g is not None
    assert g.n_rings >= 5
    assert int((g.ring_cat[:, 5] == 1).sum()) >= 2  # >= 2 sugar-like pyranose rings detected
    assert g.n_lg_edges > 0
    assert int((g.lg_cat[:, 1] == 1).sum()) > 0     # same-ring line-graph edges
    assert int((g.lg_cat[:, 2] == 1).sum()) > 0     # exocyclic-ring junction edges
    assert int((g.frag_type == 1).sum()) > 0        # 2-bond RDA ring cuts
    assert int((g.frag_type == 4).sum()) > 0        # 1-exo + 2-ring 3-bond cascades
    assert int((g.frag_type == 5).sum()) > 0        # 2-exo + 2-ring 4-bond cascades
    assert g.n_frags <= RX.MAX_FRAGS

    # Acyclic molecule (0 rings) must also featurize cleanly
    g_acyc = RX.featurize_molecule("CCCCCCCCCCCCCCCC(=O)OCC(O)CO")
    assert g_acyc is not None
    assert g_acyc.n_rings == 0
    assert g_acyc.ring_cat.shape == (0, 6)
    assert g_acyc.n_lg_edges > 0


def test_substructure_gated_carriers_even_electron_and_no_counterion_bloat() -> None:
    # 1. Substructure motif gating: same elemental formula (C6H10O3N) with motif bits toggled OFF vs ON
    fm = np.array([150.10, 150.10, 150.10], dtype=np.float64)
    fe = np.array(
        [
            [6, 10, 3, 1, 0, 0, 0, 0],  # 1-cut single bond, ZERO substructure motifs
            [6, 10, 3, 1, 0, 0, 0, 0],  # 1-cut single bond, ALL 5 substructure motifs
            [6, 10, 3, 1, 0, 0, 0, 0],  # 2-cut single bond, ALL 5 substructure motifs
        ],
        dtype=np.uint8,
    )
    ft = np.array([0, 0, 1], dtype=np.uint8)
    nc = np.array([1, 1, 2], dtype=np.uint8)
    all_motifs = RX.MOTIF_BIT_COO | RX.MOTIF_BIT_CH2O | RX.MOTIF_BIT_KETENE | RX.MOTIF_BIT_NH3 | RX.MOTIF_BIT_2OH
    mf = np.array([RX.MOTIF_BIT_ALL_SGL, all_motifs | RX.MOTIF_BIT_ALL_SGL, all_motifs | RX.MOTIF_BIT_ALL_SGL], dtype=np.uint8)

    smz, sv = RX.compute_carrier_slots_numpy(
        fm, fe, ft, adduct=1, prec_mz=300.0, frag_n_cuts=nc, frag_motif_flags=mf
    )
    # Row 0 (no motifs): -CO2 (c3), -CH2O (c4), -C2H2O (c5), -2H2O (c6), -NH3 (c7) MUST ALL be masked OFF!
    assert not sv[0, 3:8, :].any()
    # Row 1 (all motifs, 1-cut single bond): c3..c7 active on {-1, 0, +1}H, FORBIDDEN on {-2, +2}H (Even-Electron Rule!)
    for ci in (3, 4, 5, 6, 7):
        assert sv[1, ci, 1] and sv[1, ci, 2] and sv[1, ci, 3]
        assert not sv[1, ci, 0] and not sv[1, ci, 4]
    # Base carrier (c0) on 1-cut single bond also forbids {-2, +2}H
    assert not sv[1, 0, 0] and not sv[1, 0, 4]
    assert sv[1, 0, 1] and sv[1, 0, 2] and sv[1, 0, 3]
    # Row 2 (all motifs, 2-cut single bond): base & -H2O allow {-2, +2}H; -CH2O/-C2H2O forbid +2H; -NH3 forbids {-2, +2}H
    assert sv[2, 0, 0] and sv[2, 0, 4]
    assert sv[2, 1, 0] and sv[2, 1, 4]
    assert sv[2, 4, 0] and not sv[2, 4, 4]
    assert sv[2, 5, 0] and not sv[2, 5, 4]
    assert not sv[2, 7, 0] and not sv[2, 7, 4]

    # 2. ZERO implausible frag+HCOO-, frag+Cl-, or frag+NH4+ channels on any cleaved sub-fragment!
    g = RX.featurize_molecule("COc1ccccc1C(=O)O")
    assert g is not None
    for aid, forbidden_ion in ((8, RX.HCOO_ION), (9, RX.CL_ION), (5, RX.NH4_ION)):
        pmz_a = g.mol_mass + float(RX.ADDUCT_PREC_OFFSET[aid])
        smz_a, sv_a = RX.compute_carrier_slots_numpy(
            g.frag_mass, g.frag_elem, g.frag_type, adduct=aid, prec_mz=pmz_a,
            frag_loss_id=g.frag_loss_id, frag_n_cuts=g.frag_n_cuts, frag_motif_flags=g.frag_motif_flags,
        )
        non_loss = g.frag_type != 3
        for fi in np.flatnonzero(non_loss):
            valid_f = smz_a[fi][sv_a[fi]]
            if valid_f.size:
                assert np.min(np.abs(valid_f - (float(g.frag_mass[fi]) + forbidden_ion))) > 0.5

    # 3. Formate counterion (44.9982 Da) & [M-H]- exist with include_parent_adduct_peaks=True, excluded when False
    pmz_formate = g.mol_mass + float(RX.ADDUCT_PREC_OFFSET[8])
    smz_f, sv_f = RX.compute_carrier_slots_numpy(
        g.frag_mass, g.frag_elem, g.frag_type, adduct=8, prec_mz=pmz_formate,
        frag_loss_id=g.frag_loss_id, frag_n_cuts=g.frag_n_cuts, frag_motif_flags=g.frag_motif_flags,
        include_parent_adduct_peaks=True,
    )
    valid_f = smz_f[sv_f]
    assert np.min(np.abs(valid_f - RX.HCOO_ION)) < 1e-4
    assert np.min(np.abs(valid_f - (g.mol_mass - RX.PROTON_MASS))) < 1e-4

    smz_no_p, sv_no_p = RX.compute_carrier_slots_numpy(
        g.frag_mass, g.frag_elem, g.frag_type, adduct=8, prec_mz=pmz_formate,
        frag_loss_id=g.frag_loss_id, frag_n_cuts=g.frag_n_cuts, frag_motif_flags=g.frag_motif_flags,
        include_parent_adduct_peaks=False,
    )
    is_parent_or_ci = (g.frag_type == 3) & ((g.frag_loss_id == 0) | (g.frag_loss_id == RX.COUNTERION_LOSS_ID))
    assert not sv_no_p[is_parent_or_ci].any()

    # On [M+H]+, adduct_dissoc must NOT duplicate precursor peak
    pmz_mh = g.mol_mass + float(RX.ADDUCT_PREC_OFFSET[1])
    smz_p, sv_p = RX.compute_carrier_slots_numpy(
        g.frag_mass, g.frag_elem, g.frag_type, adduct=1, prec_mz=pmz_mh,
        frag_loss_id=g.frag_loss_id, frag_n_cuts=g.frag_n_cuts, frag_motif_flags=g.frag_motif_flags,
    )
    is_ad = (g.frag_type == 3) & (g.frag_loss_id == 0)
    ad_mzs = smz_p[is_ad][sv_p[is_ad]]
    assert np.all(np.abs(ad_mzs - pmz_mh) >= 0.05)


# ----------------------------------------------------------------------------- 2. Architecture, slot parity, B2 zero-sync & gradients


def test_default_param_budget_and_100pct_tracked_coverage() -> None:
    model = M.RingExoFwdModel(M.RingExoConfig())
    n_params = M.verify_tracked_module_coverage(model)
    assert 25_000_000 <= n_params <= 32_000_000, f"Expected 25-32M params, got {n_params:,}"
    assert len(M.TRACKED_MODULES) == 27


def test_pytorch_vs_numpy_slot_parity_all_adducts_and_unknown_polarity() -> None:
    model = M.RingExoFwdModel(_tiny_cfg()).eval()
    smis = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2OC2OC(CO)C(O)C(O)C2O)ccc1O",
        "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",
        "CCCCCCCCCCCCCCCC(=O)OCC(O)CO",
    ]
    gs = [RX.featurize_molecule(s, max_frags=128, max_rings=8) for s in smis]
    assert all(g is not None for g in gs)

    # Check all 11 adducts PLUS unknown (0) routed across both positive (pol=1) and negative (pol=2) polarities!
    cases: list[tuple[int, int]] = [(aid, int(RX.ADDUCT_POLARITY[aid])) for aid in range(1, len(RX.ADDUCTS))]
    cases.extend([(0, 0), (0, 1), (0, 2)])
    for aid, pol in cases:
        eff_aid = RX.resolve_effective_carrier_adduct(aid, pol)
        pmzs = [g.mol_mass + float(RX.ADDUCT_PREC_OFFSET[eff_aid]) for g in gs]  # type: ignore[union-attr]
        b = M.collate_graphs(
            gs,  # type: ignore[arg-type]
            adducts=[aid] * 3,
            polarities=[pol] * 3,
            instruments=[1, 2, 3],
            ce_kinds=[1, 2, 0],
            ce_evs=[20.0, 40.0, 0.0],
            ce_knowns=[True, True, False],
            precursor_mzs=pmzs,
        )
        with torch.no_grad():
            out = model(b)
        F_max = b["f_max"]
        smz_t = out["slot_mz"][:, :-1].reshape(3, F_max, RX.N_CARRIERS, RX.N_H_SHIFTS).numpy()
        sv_t = out["slot_valid"][:, :-1].reshape(3, F_max, RX.N_CARRIERS, RX.N_H_SHIFTS).numpy()
        for i, g in enumerate(gs):
            assert g is not None
            nmz, nv = RX.compute_carrier_slots_numpy(
                g.frag_mass, g.frag_elem, g.frag_type, aid, pmzs[i],
                frag_loss_id=g.frag_loss_id, frag_n_cuts=g.frag_n_cuts,
                frag_motif_flags=g.frag_motif_flags, polarity=pol,
            )
            nf = g.n_frags
            np.testing.assert_array_equal(sv_t[i, :nf], nv)
            if nv.any():
                assert np.max(np.abs(smz_t[i, :nf][nv] - nmz[nv])) < 1e-4


def test_pairwise_nl_bias_vectorized_exact_and_zero_sync() -> None:
    # AST check: ZERO blocking zero-arg `.any()` or `.item()` GPU->CPU sync calls in model hot paths!
    for fn in (M._PairwiseNLBias.forward, M.RingExoFwdModel._compute_slots_fp32, M.RingExoFwdModel.forward):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "any" and not node.args and not node.keywords:
                    raise AssertionError(f"Found blocking zero-arg .any() GPU->CPU sync in {fn.__qualname__}")
                if node.func.attr == "item":
                    raise AssertionError(f"Found blocking .item() GPU->CPU sync in {fn.__qualname__}")

    bias_mod = M._PairwiseNLBias(n_heads=4, n_freqs=8)
    # Include tricky near-mass pairs: exact H2O (18.0106) vs NH3 (17.0265), exact CO (27.9949) vs C2H4 (28.0313), hexose (162.0528)
    m = torch.tensor(
        [
            [464.0955, 302.0427, 284.0321, 285.0162, 274.0478, 274.0114, 150.0000],
            [316.0583, 301.0348, 288.0634, 288.0270, 272.0685, 154.0055, 154.0055],
        ],
        dtype=torch.float32,
    )
    b_out = bias_mod(m)
    assert b_out.shape == (2, 4, 7, 7)
    assert torch.isfinite(b_out).all()

    # Exact bucket verification against brute-force scalar reference (zero Fourier weights)
    with torch.no_grad():
        saved_wc = bias_mod.fourier_w_cos.clone()
        saved_ws = bias_mod.fourier_w_sin.clone()
        bias_mod.fourier_w_cos.zero_()
        bias_mod.fourier_w_sin.zero_()
        # Set bucket embedding to distinct one-hot-like scalars so any bucket mismatch is instantly detected
        n_b = bias_mod.n_buckets
        bias_mod.nl_bucket_emb.weight.copy_(torch.arange(n_b, dtype=torch.float32).unsqueeze(1).expand(n_b, 4))
        b_vec = bias_mod(m)[:, 0]  # [B, L, L] == bucket IDs!

        n_nl = len(RX.CASCADE_NL_MASSES)
        for bi in range(m.shape[0]):
            for i in range(m.shape[1]):
                for j in range(m.shape[1]):
                    dm = float(m[bi, i] - m[bi, j])
                    adm = abs(dm)
                    if adm < 0.05:
                        exp_b = 1
                    else:
                        best_sc = 1e6
                        best_k = -1
                        for k, mk in enumerate(RX.CASCADE_NL_MASSES):
                            delta = adm - mk
                            if abs(delta) <= 2.06:
                                hs = max(-2.0, min(2.0, round(delta / RX.H_MASS)))
                                err = abs(delta - hs * RX.H_MASS)
                                if err <= 0.05:
                                    sc = err + 1e-3 * abs(hs)
                                    if sc < best_sc:
                                        best_sc = sc
                                        best_k = k
                        if best_k < 0:
                            exp_b = 0
                        else:
                            exp_b = (2 + best_k) if dm > 0.0 else (2 + n_nl + best_k)
                    assert int(b_vec[bi, i, j].item()) == exp_b, f"Mismatch at ({bi},{i},{j}): got {b_vec[bi,i,j]}, exp {exp_b}"

        # Exact H2O (302.0427 - 284.0321 = 18.0106) MUST pick H2O (k=1 -> bucket 3), NOT NH3+1H (k=0 -> bucket 2)!
        assert int(b_vec[0, 1, 2].item()) == 2 + 1
        # Exact NH3 (302.0427 - 285.0162 = 17.0265) MUST pick NH3 (k=0 -> bucket 2)!
        assert int(b_vec[0, 1, 3].item()) == 2 + 0
        # Exact CO (302.0427 - 274.0478 = 27.9949) MUST pick CO (k=2 -> bucket 4)!
        assert int(b_vec[0, 1, 4].item()) == 2 + 2
        # Exact C2H4 (302.0427 - 274.0114 = 28.0313) MUST pick C2H4 (k=3 -> bucket 5)!
        assert int(b_vec[0, 1, 5].item()) == 2 + 3

        # Restore Fourier weights & verify factorized Fourier component against brute-force cos/sin
        bias_mod.fourier_w_cos.copy_(saved_wc)
        bias_mod.fourier_w_sin.copy_(saved_ws)
        bias_mod.nl_bucket_emb.weight.zero_()
        b_f = bias_mod(m)
        dm = m[:, :, None] - m[:, None, :]
        ang = dm.unsqueeze(-1) * bias_mod.omega.view(1, 1, 1, -1)
        ref = torch.einsum("bijk,hk->bhij", torch.cos(ang), bias_mod.fourier_w_cos) + torch.einsum(
            "bijk,hk->bhij", torch.sin(ang), bias_mod.fourier_w_sin
        )
        assert float((b_f - ref).abs().max().item()) < 1e-5


def test_device_ema_foreach_lerp_exact() -> None:
    torch.manual_seed(13)
    model = M.RingExoFwdModel(_tiny_cfg())
    ema = TR.DeviceEMA(model, device=torch.device("cpu"))
    ref = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for step in range(1, 6):
        decay = min(0.99, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        ema.update(model, decay)
        for k, v in model.state_dict().items():
            ref[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)

    for k in ref:
        diff = float((ema.state[k] - ref[k]).abs().max().item())
        assert diff < 1e-6, f"EMA mismatch on {k}: {diff}"

    # Verify swap_into / restore preserves live weights bit-for-bit
    live_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    orig = ema.swap_into(model)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, ema.state[k], rtol=0.0, atol=0.0)
    ema.restore(model, orig)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, live_before[k], rtol=0.0, atol=0.0)


def test_gradient_flow_all_conditioning_and_dual_space_loss() -> None:
    torch.manual_seed(7)
    model = M.RingExoFwdModel(_tiny_cfg())
    smis = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2OC2OC(CO)C(O)C(O)C2O)ccc1O",
        "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",
        "CC(=O)Oc1ccccc1C(=O)O",
    ]
    gs = [RX.featurize_molecule(s, max_frags=128, max_rings=8) for s in smis]
    pmzs = [g.mol_mass + float(RX.ADDUCT_PREC_OFFSET[a]) for g, a in zip(gs, [1, 2, 3])]  # type: ignore[union-attr]
    batch = M.collate_graphs(
        gs,  # type: ignore[arg-type]
        adducts=[1, 2, 3],
        instruments=[1, 2, 3],
        ce_kinds=[1, 2, 0],
        ce_mins=[20.0, 20.0, 0.0],
        ce_evs=[20.0, 40.0, 0.0],
        ce_maxs=[20.0, 60.0, 0.0],
        ce_knowns=[True, True, False],
        precursor_mzs=pmzs,
    )
    out = model(batch)
    true_mz = torch.zeros((3, 6), dtype=torch.float32)
    true_int = torch.zeros((3, 6), dtype=torch.float32)
    true_valid = torch.zeros((3, 6), dtype=torch.bool)
    for i in range(3):
        vmz = out["slot_mz"][i][out["slot_valid"][i]]
        vmz = vmz[vmz <= pmzs[i] - 12.0]
        pick = vmz[:6]
        L = len(pick)
        true_mz[i, :L] = pick
        true_int[i, :L] = torch.linspace(0.2, 1.0, L)
        true_valid[i, :L] = True

    loss, metrics = LOSS.compute_dual_space_loss(out, true_mz, true_int, true_valid)
    assert torch.isfinite(loss) and 0.0 <= float(loss.item()) <= 1.0
    assert metrics["nl_frac"] == 1.0
    loss.backward()

    for mod_name in (
        "cond_enc.adduct_emb",
        "cond_enc.instrument_emb",
        "cond_enc.ce_kind_emb",
        "cond_enc.polarity_emb",
        "cond_enc.ce_cont_mlp",
        "lg_enc",
        "ring_enc",
        "nl_pair_bias",
        "dual_layers",
        "frag_transformer",
        "peak_head",
        "prec_head",
    ):
        g_norm = sum(float(p.grad.detach().norm().item()) for _k, p in M._iter_tracked_params(model, mod_name) if p.grad is not None)
        assert g_norm > 0.0, f"Zero gradient in {mod_name}!"


def test_nl_loss_cancels_systematic_calibration_drift() -> None:
    logits = torch.tensor([[2.0, 2.0, 0.0]], dtype=torch.float32)
    slot_mz = torch.tensor([[100.000, 200.000, 300.000]], dtype=torch.float32)
    slot_valid = torch.tensor([[True, True, True]])
    theo_prec = torch.tensor([300.000], dtype=torch.float32)
    drift = 0.020
    out = {
        "logits": logits,
        "slot_mz": slot_mz,
        "slot_valid": slot_valid,
        "prec_mz": theo_prec + drift,
        "theo_prec_mz": theo_prec,
    }
    true_mz = torch.tensor([[100.000 + drift, 200.000 + drift]], dtype=torch.float32)
    true_int = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    true_valid = torch.tensor([[True, True]])
    _loss, m = LOSS.compute_dual_space_loss(out, true_mz, true_int, true_valid)
    assert m["cos_sqrt_frag"] == 0.0
    assert m["cos_sqrt_nl"] > 0.99
    assert m["ent_nl"] > 0.99


# ----------------------------------------------------------------------------- 3. Inference, Real Unstripped Stereo, P3 == 0.0 & Guards


def test_inference_unstripped_chiral_stereo_unknown_adduct_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = M.RingExoFwdModel(_tiny_cfg()).eval()
    ckpt_p = M.save_checkpoint(tmp_path / "tiny.pt", model, meta={"epoch": 1, "global_step": 10})
    reloaded, meta = M.load_checkpoint(ckpt_p, device="cpu", use_ema=False)
    assert meta["epoch"] == 1

    # Explicit UNSTRIPPED (R)/(S) and (E)/(Z) chiral pairs, scored independently with fresh graph_cache=None!
    smis_a = [
        "C[C@H](O)C(=O)N[C@@H](Cc1ccccc1)C(=O)O",
        "C/C=C/C(=O)Oc1ccc(O)cc1",
    ]
    smis_b = [
        "C[C@@H](O)C(=O)N[C@H](Cc1ccccc1)C(=O)O",
        "C/C=C\\C(=O)Oc1ccc(O)cc1",
    ]
    q_real = {
        "m0": [{
            "mz": [120.081, 166.086],
            "inten": [0.6, 1.0],
            "precursor_mz": 238.1074,
            "adduct": "[M+H]+",
            "instrument_type": "timsTOF",
            "ce_ev": [20.0, 40.0],
        }],
        # Also test unknown adduct + negative ionization mode (routes cleanly to [M-H]-!)
        "m1": [{
            "mz": [67.018, 109.029],
            "inten": [0.5, 1.0],
            "precursor_mz": 177.8000,  # deliberately off-mass so infer_adduct returns 0 (unknown)
            "adduct": "unknown",
            "ionization_mode": "negative",
            "instrument_type": "timsTOF",
            "ce_ev": 25.0,
        }],
    }
    q_blind = {
        k: [{
            "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
            "ionization_mode": v[0].get("ionization_mode", "positive"), "instrument_type": "timsTOF", "ce_ev": 30.0,
        }]
        for k, v in q_real.items()
    }
    mids = ["m0", "m1"]
    s1 = INF.score_candidate_queries(model, smis_a, mids, q_real, device="cpu", batch_size=2, n_proc=1, graph_cache=None, use_amp=False)
    s2_a = INF.score_candidate_queries(reloaded, smis_a, mids, q_real, device="cpu", batch_size=2, n_proc=1, graph_cache=None, use_amp=False)
    s2_b = INF.score_candidate_queries(reloaded, smis_b, mids, q_real, device="cpu", batch_size=2, n_proc=1, graph_cache=None, use_amp=False)
    s2_both = INF.score_candidate_queries(reloaded, smis_a + smis_b, mids + mids, q_real, device="cpu", batch_size=4, n_proc=1, graph_cache=None, use_amp=False)
    sb = INF.score_candidate_queries(reloaded, smis_a, mids, q_blind, device="cpu", batch_size=2, n_proc=1, graph_cache=None, use_amp=False)

    for k in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        np.testing.assert_array_equal(s1[k], s2_a[k])                       # weights_only=True bit-exact
        np.testing.assert_array_equal(s2_a[k], s2_b[k])                     # true unstripped chiral P3 stereo == 0.0 (2-call CPU)
        np.testing.assert_array_equal(s2_both[k][:2], s2_both[k][2:])       # single-call A+B deduplicated P3 stereo == 0.0 (CUDA-safe)
        assert float(np.max(np.abs(sb[k]))) == 0.0                          # P3 blind == 0.0
        assert np.all((s2_a[k] >= 0.0) & (s2_a[k] <= 1.0))


def test_verify_dev04_bundle_sha256_and_forbidden_guard(tmp_path: Path) -> None:
    req_names = (
        "candidates.parquet",
        "molecules.parquet",
        "queries_up_to_3_spectra.parquet",
        "queries_up_to_16_spectra.parquet",
        "s_sel_p1_donors.parquet",
        "s_sel_rows.parquet",
    )
    fmap = {}
    for fn in req_names:
        p = tmp_path / fn
        payload = f"dummy-{fn}".encode()
        p.write_bytes(payload)
        fmap[fn] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (tmp_path / "bundle_info.json").write_text(json.dumps({"casmi_files_read": 0, "files": fmap}))

    res = CR.verify_dev04_bundle(tmp_path, verify_sha256=True)
    assert res["casmi_files_read"] == 0
    assert res["all_sha256_verified"] is True
    assert all(res["files"][fn]["sha256_verified"] is True for fn in req_names)

    # Also test fail-closed verification using explicit expected_files when bundle_info.json omits `files`
    (tmp_path / "bundle_info.json").write_text(json.dumps({"casmi_files_read": 0}))
    res_unpinned = CR.verify_dev04_bundle(tmp_path, verify_sha256=True)
    assert res_unpinned["all_sha256_verified"] is False
    res_pinned = CR.verify_dev04_bundle(tmp_path, verify_sha256=True, expected_files=fmap)
    assert res_pinned["all_sha256_verified"] is True

    # Tampered SHA-256 must raise ValueError under pinned expected_files
    (tmp_path / "candidates.parquet").write_bytes(b"TAMPERED-candidates")
    with pytest.raises(ValueError):
        CR.verify_dev04_bundle(tmp_path, verify_sha256=True, expected_files=fmap)

    # Forbidden CASMI filename must raise PermissionError
    (tmp_path / "candidates.parquet").write_bytes(b"dummy-candidates.parquet")
    (tmp_path / "casmi_leak.parquet").write_bytes(b"bad")
    with pytest.raises(PermissionError):
        CR.verify_dev04_bundle(tmp_path, verify_sha256=True, expected_files=fmap)


def test_security_locks_e180_cap_and_phase0_gate() -> None:
    with pytest.raises(PermissionError):
        DS._guard_path(Path("/tmp/casmi2022/spectra.npz"))
    with pytest.raises(PermissionError):
        INF._guard(Path("/tmp/sealed_1_3/queries.parquet"))
    with pytest.raises(PermissionError):
        INF._guard(Path("/tmp/final_slice_t1.txt"))

    with pytest.raises(ValueError):
        DS.sample_epoch_indices(
            np.arange(10), np.arange(10, 20), e180_frac=0.30, rng=np.random.default_rng(0)
        )

    fake_rep = {
        "p3_pass": True,
        "p3_blind_max_abs": 0.0,
        "p3_stereo_max_abs_diff": 0.0,
        "diagnostics_u16_native": {
            "by_dataset": {
                "enveda_natural_products": {
                    "ringexo_hybrid": {"mrr25": 0.39},
                    "ringexo_entropy": {"mrr25": 0.45},
                    "ringexo_nl_hybrid": {"mrr25": 0.42},
                }
            }
        },
    }
    go_low, _ = CR.check_phase0_gate(fake_rep, p0_health_rc=0, min_enveda_mrr=0.40)
    assert go_low is False  # entropy=0.45 MUST NOT rescue hybrid=0.39!

    fake_rep["diagnostics_u16_native"]["by_dataset"]["enveda_natural_products"]["ringexo_hybrid"]["mrr25"] = 0.41
    go_bad_mh, _ = CR.check_phase0_gate(fake_rep, p0_health_rc=1, min_enveda_mrr=0.40)
    assert go_bad_mh is False

    go_ok, _ = CR.check_phase0_gate(fake_rep, p0_health_rc=0, min_enveda_mrr=0.40)
    assert go_ok is True


def test_variance_preserving_multi_forward_blend() -> None:
    rng = np.random.default_rng(42)
    s_mol = np.repeat(np.arange(10), 20)
    g2 = rng.normal(0.5, 0.2, size=200)
    f2 = rng.normal(0.4, 0.15, size=200)
    fg3 = rng.normal(0.45, 0.18, size=200)
    rx = rng.normal(0.42, 0.16, size=200)
    blended, stats = blend_multi_forward_into_glacier_slot(
        g2, [(f2, 0.07), (fg3, 0.14), (rx, 0.14)], s_mol, 10
    )
    assert stats["n_blended"] == 10
    assert stats["max_std_err"] < 1e-12
    assert stats["max_mean_err"] < 1e-12
    assert blended.shape == g2.shape

    with pytest.raises(ValueError):
        blend_multi_forward_into_glacier_slot(g2, [(rx, -0.05)], s_mol, 10)
    with pytest.raises(ValueError):
        blend_multi_forward_into_glacier_slot(g2, [(f2, 0.6), (rx, 0.6)], s_mol, 10)


def test_optimizer_param_groups_cover_100pct_params() -> None:
    model = M.RingExoFwdModel(_tiny_cfg())
    groups = TR.build_optimizer_param_groups(model, lr=6e-4, cond_emb_lr_mult=4.0, cond_mlp_lr_mult=2.0)
    assert len(groups) == 5
    names = {g["name"] for g in groups}
    assert "cond_emb_fast" in names and "backbone_decay" in names


def test_searchsorted_peak_matching_exact_equivalence() -> None:
    torch.manual_seed(17)
    B, T, K = 8, 60, 2048
    tmz = torch.rand(B, T) * 600.0 + 40.0
    tmask = torch.rand(B, T) > 0.25
    tmask[0, :] = False  # Edge case: completely empty target spectrum
    smz = torch.rand(B, K) * 600.0 + 40.0
    smask = torch.rand(B, K) > 0.30
    tol = torch.clamp(tmz * (LOSS.TOL_PPM * 1e-6), min=LOSS.TOL_DA)

    diff = torch.abs(tmz.unsqueeze(2) - smz.unsqueeze(1))
    in_m = (diff <= tol.unsqueeze(2)) & tmask.unsqueeze(2) & smask.unsqueeze(1)
    md_ref, am_ref = diff.masked_fill(~in_m, 1e6).min(dim=1)
    hm_ref = md_ref < 1e5

    am_fast, hm_fast = LOSS._match_peaks_searchsorted(tmz, tmask, tol, smz, smask)
    assert torch.equal(hm_ref, hm_fast)
    assert torch.equal(am_ref[hm_ref], am_fast[hm_ref])
    assert not hm_fast[0].any()


def test_persistent_worker_dataloader_multi_epoch_safe() -> None:
    smis = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2OC2OC(CO)C(O)C(O)C2O)ccc1O",
        "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CCCCCCCCCCCCCCCC(=O)OCC(O)CO",
    ]
    mgs = [RX.featurize_molecule(s, max_frags=128, max_rings=8) for s in smis]
    n_spec = 12
    sp = {
        "mol_idx": np.array([i % 4 for i in range(n_spec)], dtype=np.int32),
        "adduct": np.array([1 + (i % 3) for i in range(n_spec)], dtype=np.int8),
        "polarity": np.array([1, 2, 1] * 4, dtype=np.int8),
        "instrument": np.array([1, 2, 3, 4] * 3, dtype=np.int8),
        "ce_kind": np.array([1, 2, 0] * 4, dtype=np.int8),
        "ce_min": np.full(n_spec, 20.0, dtype=np.float32),
        "ce_ev": np.full(n_spec, 30.0, dtype=np.float32),
        "ce_max": np.full(n_spec, 40.0, dtype=np.float32),
        "ce_known": np.ones(n_spec, dtype=np.bool_),
        "prec_mz": np.array([mgs[i % 4].mol_mass + 1.007276 for i in range(n_spec)], dtype=np.float32),  # type: ignore[union-attr]
        "peak_ptr": np.arange(0, (n_spec + 1) * 3, 3, dtype=np.int64),
        "peak_mz": np.tile(np.array([100.05, 150.08, 200.10], dtype=np.float32), n_spec),
        "peak_int": np.tile(np.array([0.3, 0.7, 1.0], dtype=np.float32), n_spec),
    }
    sw = np.ones(n_spec, dtype=np.float32)
    loader, sampler = TR.build_train_dataloader(
        sp, mgs, sw,
        adduct_drop=0.1, inst_drop=0.1, ce_drop=0.1,
        seed=2026, num_workers=2, pin_memory=False,
    )
    # Epoch 1: 3 batches of size 4
    sampler.set_batches([np.arange(0, 4), np.arange(4, 8), np.arange(8, 12)])
    ep1_sizes = [int(p[0]["batch_size"]) for p in loader if p is not None]
    assert ep1_sizes == [4, 4, 4]
    # Epoch 2: 2 batches of size 6 (verifies persistent_workers picks up mutated sampler cleanly!)
    sampler.set_batches([np.arange(0, 6), np.arange(6, 12)])
    ep2_sizes = [int(p[0]["batch_size"]) for p in loader if p is not None]
    assert ep2_sizes == [6, 6]


def test_null_ce_policy_merge204060_and_stepped() -> None:
    torch.manual_seed(19)
    model = M.RingExoFwdModel(_tiny_cfg()).eval()
    smis_a = ["C[C@H](O)C(=O)N[C@@H](Cc1ccccc1)C(=O)O"]
    smis_b = ["C[C@@H](O)C(=O)N[C@H](Cc1ccccc1)C(=O)O"]
    q_null = {
        "m0": [{
            "mz": [120.081, 166.086],
            "inten": [0.6, 1.0],
            "precursor_mz": 238.1074,
            "adduct": "[M+H]+",
            "instrument_type": "timsTOF",
            "ce_ev": None,
        }]
    }
    q_blind = {
        "m0": [{
            "mz": [], "inten": [], "precursor_mz": 238.1074,
            "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": None,
        }]
    }
    s_nat = INF.score_candidate_queries(model, smis_a, ["m0"], q_null, device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="native")
    s_stp = INF.score_candidate_queries(model, smis_a, ["m0"], q_null, device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="stepped204060")
    s_mrg_a = INF.score_candidate_queries(model, smis_a, ["m0"], q_null, device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="merge204060")
    s_mrg_b = INF.score_candidate_queries(model, smis_b, ["m0"], q_null, device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="merge204060")
    s_bld = INF.score_candidate_queries(model, smis_a, ["m0"], q_blind, device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="merge204060")

    for k in ("hybrid", "cosine", "entropy", "nl_hybrid"):
        assert 0.0 <= float(s_mrg_a[k][0]) <= 1.0
        assert 0.0 <= float(s_stp[k][0]) <= 1.0
        assert float(s_mrg_a[k][0]) == float(s_mrg_b[k][0])  # exact P3 stereo == 0.0 under merge204060
        assert float(s_bld[k][0]) == 0.0                     # exact P3 blind == 0.0 under merge204060
    # merge204060 must genuinely differ from native missing-CE prediction
    assert abs(float(s_mrg_a["hybrid"][0]) - float(s_nat["hybrid"][0])) > 1e-6

    with pytest.raises(ValueError):
        INF.score_candidate_queries(model, smis_a, ["m0"], q_null, null_ce_policy="invalid_policy")


def test_verify_resume_checkpoint_fail_closed(tmp_path: Path) -> None:
    model = M.RingExoFwdModel(_tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    snap = M.snapshot_init_weights(model)
    ck_p = M.save_checkpoint(
        tmp_path / "resume_ep5.pt",
        model,
        ema_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        optimizer_state=opt.state_dict(),
        init_snap=snap,
        meta={"epoch": 5, "global_step": 11670, "best_val_score": 0.61864},
    )
    h = hashlib.sha256(ck_p.read_bytes()).hexdigest()

    info = CR.verify_resume_checkpoint(ck_p, expected_sha256=h, total_epochs=24)
    assert info["sha256_verified"] is True
    assert info["start_epoch"] == 5
    assert info["global_step"] == 11670

    # Wrong SHA-256 must fail closed
    with pytest.raises(ValueError):
        CR.verify_resume_checkpoint(ck_p, expected_sha256="0" * 64, total_epochs=24)

    # Already at total_epochs must fail closed
    with pytest.raises(ValueError):
        CR.verify_resume_checkpoint(ck_p, expected_sha256=h, total_epochs=5)

    # Missing optimizer_state_dict must fail closed
    bad_p = M.save_checkpoint(tmp_path / "no_opt.pt", model, meta={"epoch": 5})
    with pytest.raises(ValueError):
        CR.verify_resume_checkpoint(bad_p, total_epochs=24)


def test_blend_variance_locked_channel_post_f7() -> None:
    rng = np.random.default_rng(99)
    s_mol = np.repeat(np.arange(10), 20)
    sp_base = rng.normal(1.2, 0.35, size=200)
    rx = rng.normal(0.45, 0.12, size=200)
    fg3 = rng.normal(0.50, 0.14, size=200)

    blended, stats = blend_variance_locked_channel(sp_base, [(fg3, 0.10), (rx, 0.12)], s_mol, 10)
    assert stats["n_blended"] == 10
    assert stats["max_std_err"] < 1e-12
    assert stats["max_mean_err"] < 1e-12
    assert blended.shape == sp_base.shape

    with pytest.raises(ValueError):
        blend_variance_locked_channel(sp_base, [(rx, -0.05)], s_mol, 10)
    with pytest.raises(ValueError):
        blend_variance_locked_channel(sp_base, [(fg3, 0.6), (rx, 0.6)], s_mol, 10)


def test_nested_oof_select_covers_all_folds() -> None:
    folds = np.array([0, 1, 2, 3, 4] * 4, dtype=np.int64)
    n_mol = len(folds)
    base_arr = np.full(n_mol, 0.50, dtype=np.float64)
    cand_arr = np.full(n_mol, 0.60, dtype=np.float64)
    base_res = {
        "stack_0501": {"noref": base_arr, "twins": base_arr, "nolib": base_arr},
        "stack_w22b": {"noref": base_arr, "twins": base_arr, "nolib": base_arr},
    }
    grid_runs = {
        "w0": base_res,
        "w1": {
            "stack_0501": {"noref": cand_arr, "twins": cand_arr, "nolib": cand_arr},
            "stack_w22b": {"noref": cand_arr, "twins": cand_arr, "nolib": cand_arr},
        },
    }
    slices = {"all": np.ones(n_mol, dtype=bool)}
    rep = _nested_oof_select(grid_runs, base_res, folds, slices, n_mol)
    for stk in ("stack_0501", "stack_w22b"):
        assert set(rep[stk]["chosen_by_fold"].values()) == {"w1"}
        m = rep[stk]["metrics"]["noref"]["all"]
        assert abs(m["cand"] - 0.60) < 1e-9
        assert abs(m["delta"] - 0.10) < 1e-9


def test_stage15_sample_weights_and_param_groups() -> None:
    model = M.RingExoFwdModel(_tiny_cfg())
    groups = TR15.build_s15_param_groups(model, lr=1.5e-4, slow_emb_lr_mult=10.0, cond_mlp_lr_mult=3.0)
    by_name = {g["name"]: g for g in groups}
    assert "slow_emb_fast" in by_name
    assert "high_norm_tiny_emb_fast" in by_name
    assert abs(by_name["slow_emb_fast"]["lr"] - 1.5e-4 * 10.0) < 1e-12
    assert abs(by_name["high_norm_tiny_emb_fast"]["lr"] - 1.5e-4 * 20.0) < 1e-12
    assert by_name["slow_emb_fast"]["weight_decay"] == 0.0
    assert by_name["high_norm_tiny_emb_fast"]["weight_decay"] == 0.0
    assert abs(by_name["cond_mlp_decay"]["lr"] - 1.5e-4 * 3.0) < 1e-12
    assert sum(len(g["params"]) for g in groups) == sum(1 for p in model.parameters() if p.requires_grad)

    # Synthetic Stage-1.5 weighting check: Na/K gets 2.5x non-e180 & 1.5x e180; >500 Da & formate get 1.5x
    n_s = 6
    sp = {
        "mol_idx": np.arange(n_s, dtype=np.int32),
        "is_e180": np.array([False, False, False, False, True, True]),
        "instrument": np.array([2, 2, 2, 2, 1, 1], dtype=np.int8),  # Orbitrap non-e180, timsTOF e180
        "adduct": np.array([
            RX.ADDUCT_TO_ID["[M+H]+"],
            RX.ADDUCT_TO_ID["[M+Na]+"],
            RX.ADDUCT_TO_ID["[M+H]+"],
            RX.ADDUCT_TO_ID["[M+CH2O2-H]-"],
            RX.ADDUCT_TO_ID["[M+H]+"],
            RX.ADDUCT_TO_ID["[M+K]+"],
        ], dtype=np.int8),
    }
    masses = np.array([250.0, 250.0, 620.0, 250.0, 250.0, 250.0], dtype=np.float32)
    tr_mask = np.ones(n_s, dtype=bool)
    # Use high fake add_counts via duplicating baseline [M+H]+ so rare-adduct boost doesn't obscure ratios
    # Actually directly compare ratios when rare-adduct threshold applies cleanly:
    w = TR15.compute_stage15_sample_weights(sp, masses, tr_mask, nak_weight=2.5, heavy_weight=1.5, formate_weight=1.5)
    assert np.isfinite(w).all()
    assert abs(float(w.mean()) - 1.0) < 1e-5
    # [M+Na]+ non-e180 (idx 1) strictly exceeds [M+H]+ non-e180 (idx 0) and [M+H]+ e180 (idx 4)
    assert float(w[1]) > float(w[0])
    assert float(w[5]) > float(w[4])  # e180 [M+K]+ gets 1.5x over e180 [M+H]+
    assert abs(float(w[5] / w[4]) - 1.5) < 1e-5
    # Hard cap <= 2.5x even if a caller passes nak_weight > 2.5
    w_clipped = TR15.compute_stage15_sample_weights(sp, masses, tr_mask, nak_weight=9.0, heavy_weight=1.5, formate_weight=1.5)
    assert abs(float(w_clipped[1] / w_clipped[4]) - 2.5) < 1e-5
    assert abs(float(w_clipped[5] / w_clipped[4]) - 1.5) < 1e-5


def test_train_s15_requires_ep16_record_when_init_snap_present(tmp_path: Path) -> None:
    torch.manual_seed(31)
    model = M.RingExoFwdModel(_tiny_cfg())
    snap = M.snapshot_init_weights(model)
    ckpt_p = M.save_checkpoint(
        tmp_path / "resume_with_snap.pt",
        model,
        ema_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        init_snap=snap,
        meta={"epoch": 16, "global_step": 100},
    )
    from types import SimpleNamespace
    args = SimpleNamespace(
        pack=tmp_path / "pack",
        init_ckpt=ckpt_p,
        ep16_record=None,
        out=tmp_path / "out",
        epochs=1, batch_size=2, lr=1e-4, min_lr=1e-5, slow_emb_lr_mult=10.0, cond_mlp_lr_mult=3.0,
        weight_decay=1e-4, grad_clip=1.0, ema_decay=0.9, warmup_frac=0.1, e180_frac=0.22,
        nak_weight=2.5, heavy_weight=1.5, heavy_mass_da=500.0, formate_weight=1.5,
        fwd_weight=0.7, nl_weight=0.3, adduct_drop=0.05, inst_drop=0.15, ce_drop=0.15,
        max_epoch_samples=8, val_max_samples=4, n_proc=1, num_workers=0,
        device="cpu", no_amp=True, seed=7, max_mols_smoke=4,
    )
    with pytest.raises(FileNotFoundError, match="ep16-record"):
        TR15.train_ringexo_s15(args)


def test_sim_cache_bit_exact_parity() -> None:
    torch.manual_seed(17)
    model = M.RingExoFwdModel(_tiny_cfg()).eval()
    smis = [
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    ]
    mids = ["m0", "m0", "m1"]
    q_u16 = {
        "m0": [
            {"mz": [151.003, 287.055], "inten": [0.4, 1.0], "precursor_mz": 317.0656, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": [20.0, 40.0, 60.0]},
            {"mz": [137.023, 287.055], "inten": [0.7, 1.0], "precursor_mz": 317.0656, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": None},
        ],
        "m1": [
            {"mz": [110.071, 138.066], "inten": [0.5, 1.0], "precursor_mz": 195.0877, "adduct": "[M+H]+", "instrument_type": "Orbitrap", "ce_ev": 30.0},
        ],
    }
    q_u3 = {"m0": [q_u16["m0"][0]], "m1": q_u16["m1"]}

    scache: dict = {}
    gcache: dict = {}
    s16_c = INF.score_candidate_queries(model, smis, mids, q_u16, device="cpu", batch_size=2, n_proc=1, graph_cache=gcache, sim_cache=scache, use_amp=False, null_ce_policy="merge204060")
    s16_u = INF.score_candidate_queries(model, smis, mids, q_u16, device="cpu", batch_size=2, n_proc=1, use_amp=False, null_ce_policy="merge204060")
    # Subset pass u3 hits sim_cache 100% and must match uncached u3 bit-for-bit
    s3_c = INF.score_candidate_queries(model, smis, mids, q_u3, device="cpu", batch_size=2, n_proc=1, graph_cache=gcache, sim_cache=scache, use_amp=False, null_ce_policy="merge204060")
    s3_u = INF.score_candidate_queries(model, smis, mids, q_u3, device="cpu", batch_size=2, n_proc=1, use_amp=False, null_ce_policy="merge204060")
    assert len(scache) > 0
    for k in ("hybrid", "nl_hybrid", "entropy", "cosine"):
        assert float(np.max(np.abs(s16_c[k] - s16_u[k]))) == 0.0
        assert float(np.max(np.abs(s3_c[k] - s3_u[k]))) == 0.0


def test_mass_vnp_u3b2_scorer_and_exact_reuse(tmp_path: Path) -> None:
    torch.manual_seed(23)
    model = M.RingExoFwdModel(_tiny_cfg()).eval()
    ckpt_p = M.save_checkpoint(
        tmp_path / "tiny_s15.pt",
        model,
        ema_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        meta={"epoch": 24, "global_step": 100},
    )

    pairs_df = pd.DataFrame({
        "dataset": ["enveda_natural_products", "enveda_natural_products", "timsbench_plant_standards"],
        "molecule_id": ["m_same", "m_diff", "m_diff"],
        "smiles": ["C[C@H](O)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
        "comp_key": ["k1", "k2", "k3"],
        "formula_key": ["C3H6O3", "C9H8O4", "C8H10N4O2"],
        "mol_idx": [0, 1, 2],
        "cand_row_idx": [0, 1, 2],
        "in_b2_base": [True, True, False],
        "in_b2_3a": [False, False, True],
        "in_b2_3b": [False, False, False],
    })
    scans_dev23 = pd.DataFrame({
        "dataset": ["enveda_natural_products", "timsbench_plant_standards"],
        "molecule_id": ["m_same", "m_diff"],
        "adduct": ["[M+H]+", None],
        "ionization_mode": ["positive", "positive"],
        "instrument_type": ["timsTOF", "timsTOF"],
        "precursor_mz": [91.0390, 195.0877],
        "collision_energy_ev": [[20.0, 40.0, 60.0], None],
        "ms2_mzs": [[45.034, 73.029], [110.071, 138.066]],
        "ms2_normalized_intensities": [[0.5, 1.0], [0.6, 1.0]],
    })
    # dev04 queries match m_same identically but differ on m_diff (different peak intensity)
    scans_dev04 = pd.DataFrame({
        "dataset": ["enveda_natural_products", "timsbench_plant_standards"],
        "molecule_id": ["m_same", "m_diff"],
        "adduct": ["[M+H]+", None],
        "ionization_mode": ["positive", "positive"],
        "instrument_type": ["timsTOF", "timsTOF"],
        "precursor_mz": [91.0390, 195.0877],
        "collision_energy_ev": [[20.0, 40.0, 60.0], [30.0]],
        "ms2_mzs": [[45.034, 73.029], [110.071, 138.066]],
        "ms2_normalized_intensities": [[0.5, 1.0], [0.2, 1.0]],
    })
    cand_df = pd.DataFrame({
        "dataset": ["enveda_natural_products", "timsbench_plant_standards"],
        "molecule_id": ["m_same", "m_diff"],
        "key": ["DBKEY1", "DBKEY2"],
        "orig_row": [0, 1],
        "smiles": ["C[C@H](O)C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
    })

    # Pre-score dev04_scores for exact reuse check
    sc_ref = INF.score_candidate_queries(
        model,
        cand_df["smiles"].tolist(),
        [f"{d}|{m}" for d, m in zip(cand_df["dataset"], cand_df["molecule_id"])],
        INF._build_query_dict(scans_dev04),
        device="cpu", batch_size=4, n_proc=1, use_amp=False, null_ce_policy="merge204060",
    )
    dev04_sc = cand_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
    dev04_sc["ringexo_u16_hybrid"] = sc_ref["hybrid"]
    dev04_sc["ringexo_u16_nl_hybrid"] = sc_ref["nl_hybrid"]
    dev04_sc["ringexo_u16_entropy"] = sc_ref["entropy"]
    dev04_sc["ringexo_u16_cosine"] = sc_ref["cosine"]
    dev04_sc["ringexo_u16_n_spec"] = sc_ref["n_scored_spectra"]

    p_pairs = tmp_path / "pairs.parquet"
    p_s23 = tmp_path / "s23.parquet"
    p_s04 = tmp_path / "s04.parquet"
    p_cand = tmp_path / "cand.parquet"
    p_d04 = tmp_path / "d04.parquet"
    pairs_df.to_parquet(p_pairs, index=False)
    scans_dev23.to_parquet(p_s23, index=False)
    scans_dev04.to_parquet(p_s04, index=False)
    cand_df.to_parquet(p_cand, index=False)
    dev04_sc.to_parquet(p_d04, index=False)

    rep_r = INF.score_mass_vnp_u3b2(
        ckpt_p, p_pairs, p_s23, tmp_path / "out_reuse",
        db_candidates_parquet=p_cand, dev04_scores_parquet=p_d04, dev04_queries_parquet=p_s04,
        device="cpu", batch_size=4, n_proc=1, null_ce_policy="merge204060", use_amp=False,
    )
    rep_l = INF.score_mass_vnp_u3b2(
        ckpt_p, p_pairs, p_s23, tmp_path / "out_live",
        db_candidates_parquet=p_cand, dev04_scores_parquet=None, dev04_queries_parquet=None,
        device="cpu", batch_size=4, n_proc=1, null_ce_policy="merge204060", use_amp=False,
    )
    assert rep_r["n_virtual_pairs"] == 3
    assert rep_r["db_shortlist_dev23_rows_reused_exact_match"] == 1
    assert rep_r["db_shortlist_dev23_rows_rescored_live"] == 1
    assert rep_r["db_shortlist_dev23_differing_queries"] == 1
    assert rep_r["p3"]["p3_pass"] is True
    assert rep_r["p3"]["p3_blind_max_abs"] == 0.0
    assert rep_r["p3"]["p3_stereo_max_abs_diff"] == 0.0

    vnp_df = pd.read_parquet(tmp_path / "out_reuse" / "top25_U3_B2_bio_ringexo_s15_dev23.parquet")
    for col in ("ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine", "ringexo_s15_n_spec"):
        assert col in vnp_df.columns
    db_r = pd.read_parquet(tmp_path / "out_reuse" / "dev23_db_shortlist_ringexo_s15.parquet").sort_values("key").reset_index(drop=True)
    db_l = pd.read_parquet(tmp_path / "out_live" / "dev23_db_shortlist_ringexo_s15.parquet").sort_values("key").reset_index(drop=True)
    for col in ("ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine"):
        # Reused dev04 row (batch=2) vs live virtual-shared sim_cache row (batch=3) agree to 1 FP32 ULP (<= 1e-6)
        assert float(np.max(np.abs(db_r[col].to_numpy(float) - db_l[col].to_numpy(float)))) <= 1e-6


def test_colab_run_w31a_s15_cu_and_fail_closed(tmp_path: Path) -> None:
    a100_wc = CR15.compute_s15_worst_case_cu(CR15.A100_S15_TIMEOUTS, CR15.A100_CU_PER_HR_CLIENT)
    l4_wc = CR15.compute_s15_worst_case_cu(CR15.L4_S15_TIMEOUTS, CR15.L4_CU_PER_HR_CLIENT)
    assert a100_wc["worst_case_cu"] <= CR15.A100_S15_MAX_CU
    assert l4_wc["worst_case_cu"] <= CR15.L4_S15_MAX_CU

    with pytest.raises(PermissionError):
        CR15._guard_no_casmi(Path("/tmp/casmi2022_secret.parquet"))

    # Fail-closed SHA-256 verification on corrupted file
    bad = tmp_path / "full_union_top25_pairs.parquet"
    bad.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        CR15.verify_pinned_sha256s(tmp_path, {"full_union_top25_pairs.parquet": "0" * 64}, "test")


def test_colab_run_w31a_s15_live_main_mocked_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the non-dry-run `colab_run_w31a_s15.main()` path against real `ColabSession`
    signatures (bound via `inspect.signature`) so live API / kwarg / return-type mismatches
    cannot slip past `--dry-run`, AND verify fail-closed B3 stop on incremental model_health failure.
    """
    import inspect
    import subprocess
    from pipeline.colab_client import ColabSession

    # Prepare minimal temporary input tree with verified SHA-256s
    pack_dir = tmp_path / "pack"
    bundle_dir = tmp_path / "bundle"
    w30a_dir = tmp_path / "w30a"
    out_dir = tmp_path / "out"
    for d in (pack_dir, bundle_dir, w30a_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    for fn in ("manifest.json", "molecules.parquet", "spectra.npz", "metasci_zs.npz", "metasci_zs_molecules.parquet"):
        (pack_dir / fn).write_bytes(b"dummy-pack-" + fn.encode())
    for fn in (*CR15.PINNED_DEV04_BUNDLE_FILES.keys(), "bundle_info.json"):
        (bundle_dir / fn).write_bytes(b"dummy-bundle-" + fn.encode())
    for fn in (*CR15.EXPECTED_W30A_PACK_SHA256S.keys(), "pack_manifest.json"):
        (w30a_dir / fn).write_bytes(b"dummy-w30a-" + fn.encode())

    torch.manual_seed(41)
    tiny_m = M.RingExoFwdModel(_tiny_cfg())
    init_res = M.save_checkpoint(
        tmp_path / "ringexo_v4_resume.pt",
        tiny_m,
        ema_state={k: v.detach().cpu().clone() for k, v in tiny_m.state_dict().items()},
        init_snap=M.snapshot_init_weights(tiny_m),
        meta={"epoch": 16, "global_step": 100},
    )
    ep16_best = tmp_path / "ringexo_v4_best.pt"
    ep16_best.write_bytes(b"dummy-best")
    ep16_rec = tmp_path / "ringexo_v4_best.record.json"
    ep16_rec.write_text('{"rel_l2": {}}', encoding="utf-8")

    # Patch only the external pack verifiers (we still test real build_s15_code_tar, real tar verify, real live ColabSession path)
    monkeypatch.setattr(CR15, "verify_stage1_pack", lambda *a, **kw: {"counts": {"total_spectra": 1}})
    monkeypatch.setattr(CR15, "verify_pinned_sha256s", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(CR15, "verify_dev04_bundle", lambda *a, **kw: {"files": {"ok": True}})
    monkeypatch.setattr(CR15, "verify_w30a_phase2_pack", lambda *a, **kw: {"casmi_files_read": 0})

    calls: list[tuple[str, Any]] = []

    class SignatureCheckedSession:
        """Verifies every live ColabSession call against real `ColabSession` signatures."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            bound = inspect.signature(ColabSession.__init__).bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.session = bound.arguments["session"]
            self.allocated_gpu = "A100"
            calls.append(("__init__", dict(bound.arguments)))

        def __enter__(self) -> "SignatureCheckedSession":
            calls.append(("__enter__", self.session))
            return self

        def __exit__(self, *exc: Any) -> bool:
            calls.append(("__exit__", self.session))
            return False

        def exec_python(self, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            bound = inspect.signature(ColabSession.exec_python).bind(self, *args, **kwargs)
            calls.append(("exec_python", bound.arguments["code"][:40]))
            return subprocess.CompletedProcess(args=["python"], returncode=0, stdout="OK\nEXISTS:[]\n", stderr="")

        def upload_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.upload_file_chunked).bind(self, *args, **kwargs)
            lp = Path(bound.arguments["local_path"])
            assert lp.is_file(), f"Missing local upload file: {lp}"
            calls.append(("upload_file_chunked", bound.arguments["remote_path"]))
            return str(bound.arguments["remote_path"])

        def launch_detached(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.launch_detached).bind(self, *args, **kwargs)
            calls.append(("launch_detached", bound.arguments["job_prefix"]))
            return str(bound.arguments["job_prefix"])

        def poll_remote_job(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            bound = inspect.signature(ColabSession.poll_remote_job).bind(self, *args, **kwargs)
            calls.append(("poll_remote_job", bound.arguments["job_prefix"]))
            return {"status": "done", "exit_code": 0}

        def download_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.download_file_chunked).bind(self, *args, **kwargs)
            calls.append(("download_file_chunked", bound.arguments["remote_path"]))
            return str(bound.arguments["local_path"])

    monkeypatch.setattr(CR15, "ColabSession", SignatureCheckedSession)

    base_argv = [
        "--session", "w31a-test-s15",
        "--gpus", "A100,L4",
        "--init-resume", str(init_res),
        "--ep16-best", str(ep16_best),
        "--ep16-record", str(ep16_rec),
        "--expected-resume-sha256", CR15._sha256_file(init_res),
        "--expected-best-sha256", CR15._sha256_file(ep16_best),
        "--expected-record-sha256", CR15._sha256_file(ep16_rec),
        "--pack-dir", str(pack_dir),
        "--bundle-dir", str(bundle_dir),
        "--w30a-pack-dir", str(w30a_dir),
        "--out-dir", str(out_dir),
        "--plan-out", str(tmp_path / "plan.json"),
    ]

    # Case 1: Both incremental & full model_health PASS -> full live pipeline executes cleanly & exits
    monkeypatch.setattr(CR15, "run_local_model_health_cli", lambda p: 0)
    rc = CR15.main(base_argv)
    assert rc == 0
    launched = [arg for fn, arg in calls if fn == "launch_detached"]
    assert launched == [f"{CR15.REMOTE_ROOT}/jobs/s15_train", f"{CR15.REMOTE_ROOT}/jobs/s15_score_all"]
    assert any(fn == "__exit__" for fn, _ in calls)
    uploaded = [arg for fn, arg in calls if fn == "upload_file_chunked"]
    assert f"{CR15.REMOTE_ROOT}/code.tar.gz" in uploaded
    assert f"{CR15.REMOTE_ROOT}/init/ringexo_v4_resume.pt" in uploaded
    assert f"{CR15.REMOTE_ROOT}/init/ringexo_v4_best.record.json" in uploaded

    # Case 2 (B3 fail-closed): incremental best model_health fails (rc=1) -> MUST stop BEFORE s15_score_all!
    calls.clear()
    monkeypatch.setattr(
        CR15,
        "run_local_model_health_cli",
        lambda p: 1 if p.name == "ringexo_v4_s15_best.record.json" else 0,
    )
    with pytest.raises(RuntimeError, match="Fail-closed stop BEFORE scoring"):
        CR15.main(base_argv)
    launched_fail = [arg for fn, arg in calls if fn == "launch_detached"]
    assert launched_fail == [f"{CR15.REMOTE_ROOT}/jobs/s15_train"]
    assert any(fn == "__exit__" for fn, _ in calls)


# ----------------------------------------------------------------------------- Phase-3 Stage-2 & ringexo_v4_ensemble_v1


def test_bf16_amp_capability_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """BF16 MUST enable ONLY on Ampere/Ada+ (`sm_80+`, L4/A100), NEVER on Turing T4 (`sm_75`) or CPU."""
    assert M.is_bf16_amp_supported("cpu") is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    # Turing T4 (sm_75) MUST return False (native FP32, never FP16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    assert M.is_bf16_amp_supported("cuda") is False
    # Ampere A100 (sm_80) and Ada L4 (sm_89) return True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    assert M.is_bf16_amp_supported("cuda") is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    assert M.is_bf16_amp_supported("cuda") is True
    # Even on sm_80, if bf16 hardware flag is False -> False
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert M.is_bf16_amp_supported("cuda") is False


def test_stage2_hygiene_weights_sampling_and_lr_calibration() -> None:
    # 1. Stage-1.5-calibrated LR projections across all 27 TRACKED_MODULES
    proj = TRS2.compute_s2_calibrated_lr_projections()
    assert len(proj["modules"]) == len(M.TRACKED_MODULES) == 27
    assert proj["all_27_projected_ge_0_01_ep1"] is True
    assert proj["all_27_projected_ge_0_02_ep_final"] is True
    assert proj["min_projected_rel_l2_ep1"] >= 0.013
    assert proj["min_projected_rel_l2_ep_final"] >= 0.025

    # 2. Disjoint param groups covering 100% of parameters
    model = M.RingExoFwdModel(_tiny_cfg())
    groups = TRS2.build_w31a_s2_param_groups(model, lr=1.2e-4)
    seen_ids = set()
    for g in groups:
        for p in g["params"]:
            assert id(p) not in seen_ids
            seen_ids.add(id(p))
    assert len(seen_ids) == sum(1 for p in model.parameters() if p.requires_grad)

    # 3. Exact Wave 25A timsTOF hygiene (s2a rejects native Enveda/MetaSci; s2b preserves them & remaps GNPS -> QTOF)
    tims_id = RX.INSTRUMENT_TO_ID["timsTOF"]
    qtof_id = RX.INSTRUMENT_TO_ID["QTOF"]
    sp_a = {
        "mol_idx": np.array([0, 1, 2, 3], dtype=np.int32),
        "is_e180": np.array([True, False, False, False]),
        "is_val": np.array([False, False, True, False]),
        "is_timstof_np": np.array([False, True, True, False]),
        "ce_known": np.array([True, False, False, False]),
        "instrument": np.array([tims_id, tims_id, tims_id, tims_id], dtype=np.int8),
        "adduct": np.array([1, 1, 3, 4], dtype=np.int8),
    }
    hyg_a = TRS2.apply_w25a_timstof_hygiene(sp_a, mode="s2a_leakfree")
    assert hyg_a["remapped_total"] == 3
    assert hyg_a["remaining_non_e180_stray_timstof"] == 0
    assert int(sp_a["instrument"][0]) == tims_id
    assert all(int(x) == qtof_id for x in sp_a["instrument"][1:])

    sp_b = {
        "mol_idx": np.array([0, 1, 2, 3], dtype=np.int32),
        "is_e180": np.array([False, False, False, True]),
        "is_val": np.array([False, False, False, False]),
        "is_timstof_np": np.array([True, False, False, False]),
        "is_enveda_np": np.array([False, True, False, False]),
        "is_metasci_timstof": np.array([False, False, True, False]),
        "ce_known": np.array([False, True, True, True]),
        "instrument": np.array([tims_id, tims_id, tims_id, tims_id], dtype=np.int8),
        "adduct": np.array([1, 3, 4, 1], dtype=np.int8),
    }
    hyg_b = TRS2.apply_w25a_timstof_hygiene(sp_b, mode="s2b_fulldata")
    assert hyg_b["remapped_total"] == 1
    assert hyg_b["native_enveda_timstof"] == 1
    assert hyg_b["native_metasci_timstof"] == 1
    assert int(sp_b["instrument"][0]) == qtof_id
    assert int(sp_b["instrument"][1]) == tims_id
    assert int(sp_b["instrument"][2]) == tims_id

    # 4. Bounded [0.75, 2.5] sample weights even for extreme nak_weight
    masses = np.array([250.0, 550.0, 300.0, 200.0], dtype=np.float32)
    w = TRS2.compute_w31a_s2_sample_weights(sp_b, masses, np.ones(4, dtype=bool), nak_weight=9.0, heavy_weight=1.35)
    assert float(w.min()) >= 0.75 - 1e-6
    assert float(w.max()) <= 2.5 + 1e-6

    # 5. Stratified epoch sampler enforces hard e180 <= 0.25
    rng = np.random.default_rng(123)
    with pytest.raises(ValueError, match="e180_frac"):
        TRS2.sample_w31a_s2_epoch_indices(
            pool_enveda_np=np.arange(0, 5), pool_metasci_timstof=np.arange(5, 10),
            pool_timstof_np=np.arange(10, 30), pool_new_non_tims=np.arange(30, 60),
            pool_replay_qtof=np.arange(60, 100), pool_replay_other=np.arange(100, 140),
            pool_e180=np.arange(140, 240), epoch_samples=200, rng=rng, e180_frac=0.30,
        )
    idx, cnts = TRS2.sample_w31a_s2_epoch_indices(
        pool_enveda_np=np.arange(0, 5), pool_metasci_timstof=np.arange(5, 10),
        pool_timstof_np=np.arange(10, 30), pool_new_non_tims=np.arange(30, 60),
        pool_replay_qtof=np.arange(60, 100), pool_replay_other=np.arange(100, 140),
        pool_e180=np.arange(140, 240), epoch_samples=200, rng=rng, e180_frac=0.22,
    )
    assert len(idx) == cnts["n_total"] == 200
    assert cnts["n_e180"] / cnts["n_total"] <= 0.22 + 1e-9


def test_ringexo_ensemble_v1_roundtrip_1x_featurization_and_p3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(71)
    m1 = M.RingExoFwdModel(_tiny_cfg()).eval()
    torch.manual_seed(72)
    m2 = M.RingExoFwdModel(_tiny_cfg()).eval()

    p1 = M.save_checkpoint(tmp_path / "m1.pt", m1, ema_state={k: v.clone() for k, v in m1.state_dict().items()}, meta={"epoch": 24})
    p2 = M.save_checkpoint(tmp_path / "m2.pt", m2, ema_state={k: v.clone() for k, v in m2.state_dict().items()}, meta={"epoch": 3})
    ens_p = tmp_path / "ringexo_v4_s15_s2_ens50.pt"

    man = INF.build_ringexo_ensemble_bundle(
        [p1, p2], ens_p, member_names=["s15", "s2b"], weights=[0.5, 0.5],
        combine="raw_mean", use_ema=True, default_metric="entropy",
        manifest_out=tmp_path / "manifest.json",
    )
    assert man["format"] == INF.ENSEMBLE_FORMAT
    assert man["default_metric"] == "entropy"
    assert man["weights_only_roundtrip_exact"] is True

    # Must refuse nesting ensemble inside ensemble
    with pytest.raises(ValueError, match="Refusing to nest"):
        INF.build_ringexo_ensemble_bundle([ens_p, p1], tmp_path / "nested.pt")

    # Must refuse negative or non-finite member weights when loading an ensemble bundle
    bad_w_p = tmp_path / "bad_weights.pt"
    raw_bad = torch.load(ens_p, map_location="cpu", weights_only=True)
    raw_bad["weights"] = [1.5, -0.5]
    torch.save(raw_bad, bad_w_p)
    with pytest.raises(ValueError, match="Invalid weights"):
        INF.load_ringexo_bundle(bad_w_p, device="cpu")

    h1 = INF.load_ringexo_bundle(p1, device="cpu")
    h2 = INF.load_ringexo_bundle(p2, device="cpu")
    he = INF.load_ringexo_bundle(ens_p, device="cpu")
    assert h1.is_ensemble is False and h1.default_metric == "hybrid" and h1.default_metric_explicit is False
    assert he.is_ensemble is True and he.default_metric == "entropy" and he.default_metric_explicit is True

    smis = [
        "C[C@H](O)C(=O)O",
        "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    ]
    mids = ["m0", "m1", "m2"]
    q_map = {
        "m0": [{"mz": [45.034, 73.029], "inten": [0.5, 1.0], "precursor_mz": 91.0390, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": None}],
        "m1": [{"mz": [151.003, 287.055], "inten": [0.4, 1.0], "precursor_mz": 317.0656, "adduct": "[M+H]+", "instrument_type": "timsTOF", "ce_ev": [20.0, 40.0, 60.0]}],
        "m2": [{"mz": [110.071, 138.066], "inten": [0.6, 1.0], "precursor_mz": 195.0877, "adduct": "[M+H]+", "instrument_type": "Orbitrap", "ce_ev": 30.0}],
    }
    s1 = INF.score_ringexo_bundle_queries(h1, smis, mids, q_map, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    s2 = INF.score_ringexo_bundle_queries(h2, smis, mids, q_map, device="cpu", batch_size=4, n_proc=1, use_amp=False)

    # Spy on featurize_smiles_map to prove strictly 1x shared featurization across both ensemble members
    orig_feat = INF.featurize_smiles_map
    feat_calls = []

    def _spy(*a, **kw):
        feat_calls.append(len(a[0]) if a else 0)
        return orig_feat(*a, **kw)

    monkeypatch.setattr(INF, "featurize_smiles_map", _spy)
    se = INF.score_ringexo_bundle_queries(he, smis, mids, q_map, device="cpu", batch_size=4, n_proc=1, use_amp=False)
    monkeypatch.setattr(INF, "featurize_smiles_map", orig_feat)

    assert len(feat_calls) == 1
    for met in ("hybrid", "entropy", "cosine", "nl_hybrid"):
        exp = 0.5 * s1[met].astype(np.float64) + 0.5 * s2[met].astype(np.float64)
        assert float(np.max(np.abs(se[met].astype(np.float64) - exp))) <= 1e-6

    p3 = INF.run_bundle_p3_check(he, smis, mids, q_map, device="cpu", batch_size=4, use_amp=False)
    assert p3["p3_pass"] is True
    assert p3["p3_blind_max_abs"] == 0.0
    assert p3["p3_stereo_max_abs_diff"] == 0.0


def test_eval_stage2_gates_and_s0_2_spread_ratio() -> None:
    good_rep = {
        "model_health": {"passed": True, "returncode": 0},
        "p3": {"p3_pass": True},
        "gpu_cpu_parity": {"passed": True},
        "spread_ratio_s2a_vs_s15": {
            "enveda_168": {"pass_le_1_25": True, "two_sided_ratio": 1.03},
            "timsbench_17": {"pass_le_1_25": True, "two_sided_ratio": 1.06},
            "dev04_all": {"pass_le_1_25": True, "two_sided_ratio": 1.02},
        },
        "s0_2_exposure_did_vs_s15": {
            "train_all": {"pass_le_0_10": True, "mean_did_z": 0.01},
            "train_non_e180": {"pass_le_0_10": True, "mean_did_z": 0.02},
            "unlocked_new": {"pass_le_0_10": True, "mean_did_z": -0.01},
        },
        "vs_s15_by_variant": {
            "s2a_solo": {
                "enveda_168": {"hybrid": {"delta": -0.005}, "entropy": {"delta": -0.004}, "nl_hybrid": {"delta": -0.005}},
                "timsbench_17": {"hybrid": {"delta": 0.010}, "entropy": {"delta": 0.010}, "nl_hybrid": {"delta": 0.010}},
            },
            "ens50_s15_s2a": {
                "enveda_168": {"hybrid": {"delta": 0.002}, "entropy": {"delta": 0.004}, "nl_hybrid": {"delta": 0.001}},
                "timsbench_17": {"hybrid": {"delta": 0.015}, "entropy": {"delta": 0.012}, "nl_hybrid": {"delta": 0.018}},
            },
        },
    }
    ok, _reasons = ES2.check_step_a_to_step_b_gate(good_rep)
    assert ok is True

    # Fail-closed when parity missing
    bad_par = {k: v for k, v in good_rep.items() if k != "gpu_cpu_parity"}
    assert ES2.check_step_a_to_step_b_gate(bad_par)[0] is False

    # Fail-closed when spread ratio exceeds 1.25x
    bad_sr = json.loads(json.dumps(good_rep))
    bad_sr["spread_ratio_s2a_vs_s15"]["timsbench_17"]["pass_le_1_25"] = False
    assert ES2.check_step_a_to_step_b_gate(bad_sr)[0] is False

    # Fail-closed when cherry-picking (one metric gains while another drops > 0.002)
    bad_cp = json.loads(json.dumps(good_rep))
    bad_cp["vs_s15_by_variant"]["ens50_s15_s2a"]["enveda_168"]["hybrid"]["delta"] = -0.005
    assert ES2.check_step_a_to_step_b_gate(bad_cp)[0] is False


def test_colab_run_w31a_s2_live_main_signature_checked_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise full non-dry-run `colab_run_w31a_s2.main()` against real `ColabSession` signatures
    and verify fail-closed stops on Step-A health, Step-A gate, Step-B health, and L4 CU cap assignment.
    """
    import subprocess
    from pipeline.colab_client import ColabSession

    # Verify honest CU ceilings
    a100_wc = CRS2.compute_s2_worst_case_cu(CRS2.A100_S2_TIMEOUTS, CRS2.A100_CU_PER_HR_CLIENT)
    l4_wc = CRS2.compute_s2_worst_case_cu(CRS2.L4_S2_TIMEOUTS, CRS2.L4_CU_PER_HR_CLIENT)
    assert a100_wc["worst_case_cu"] <= CRS2.A100_S2_MAX_CU
    assert l4_wc["worst_case_cu"] <= CRS2.L4_S2_MAX_CU

    init_ckpt = tmp_path / "ringexo_v4_s15_best.pt"
    init_ckpt.write_bytes(b"s15-ckpt")
    s15_scores = tmp_path / "dev04_scores_full_s15.parquet"
    s15_scores.write_bytes(b"s15-scores")
    pack_a = tmp_path / "pack_s2a"
    pack_b = tmp_path / "pack_s2b"
    bundle = tmp_path / "dev04_bundle"
    ms45 = tmp_path / "metasci45"
    for d in (pack_a, pack_b, bundle, ms45):
        d.mkdir(parents=True, exist_ok=True)
    for fn in CRS2.EXPECTED_PACK_S2A_SHA256S:
        (pack_a / fn).write_bytes(b"pa-" + fn.encode())
    for fn in CRS2.EXPECTED_PACK_S2B_SHA256S:
        (pack_b / fn).write_bytes(b"pb-" + fn.encode())
    for fn in CRS2.EXPECTED_DEV04_BUNDLE_SHA256S:
        (bundle / fn).write_bytes(b"bd-" + fn.encode())
    for fn in CRS2.EXPECTED_METASCI45_SHA256S:
        (ms45 / fn).write_bytes(b"ms-" + fn.encode())

    monkeypatch.setattr(CRS2, "EXPECTED_S15_CKPT_SHA256", CRS2._sha256_file(init_ckpt))
    monkeypatch.setattr(CRS2, "EXPECTED_S15_SCORES_SHA256", CRS2._sha256_file(s15_scores))
    monkeypatch.setattr(CRS2, "verify_pinned_sha256s", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(CRS2, "verify_w31a_s2_pack", lambda *a, **kw: {"anti_leakage": {"casmi_files_read": 0}})

    calls: list[tuple[str, Any]] = []
    gpu_to_alloc = {"gpu": "L4"}
    recorded_sess_caps: list[float] = []

    class SignatureCheckedSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            bound = inspect.signature(ColabSession.__init__).bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.session = bound.arguments["session"]
            self.allocated_gpu = gpu_to_alloc["gpu"]
            self.max_cu_budget = bound.arguments["max_cu_budget"]
            calls.append(("__init__", dict(bound.arguments)))

        def __enter__(self) -> "SignatureCheckedSession":
            calls.append(("__enter__", self.session))
            return self

        def __exit__(self, *exc: Any) -> bool:
            recorded_sess_caps.append(float(self.max_cu_budget))
            calls.append(("__exit__", self.session))
            return False

        def exec_python(self, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            bound = inspect.signature(ColabSession.exec_python).bind(self, *args, **kwargs)
            calls.append(("exec_python", bound.arguments["code"][:32]))
            return subprocess.CompletedProcess(args=["python"], returncode=0, stdout="OK\n", stderr="")

        def upload_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.upload_file_chunked).bind(self, *args, **kwargs)
            assert Path(bound.arguments["local_path"]).is_file()
            calls.append(("upload_file_chunked", bound.arguments["remote_path"]))
            return str(bound.arguments["remote_path"])

        def launch_detached(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.launch_detached).bind(self, *args, **kwargs)
            calls.append(("launch_detached", bound.arguments["job_prefix"]))
            return str(bound.arguments["job_prefix"])

        def poll_remote_job(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            bound = inspect.signature(ColabSession.poll_remote_job).bind(self, *args, **kwargs)
            calls.append(("poll_remote_job", bound.arguments["job_prefix"]))
            return {"status": "done", "exit_code": 0}

        def download_file_chunked(self, *args: Any, **kwargs: Any) -> str:
            bound = inspect.signature(ColabSession.download_file_chunked).bind(self, *args, **kwargs)
            lp = Path(bound.arguments["local_path"])
            lp.parent.mkdir(parents=True, exist_ok=True)
            if lp.name == "eval_s2a_report.json":
                lp.write_text('{"stub": true}\n', encoding="utf-8")
            else:
                lp.write_bytes(b"dl-stub")
            calls.append(("download_file_chunked", bound.arguments["remote_path"]))
            return str(lp)

    monkeypatch.setattr(CRS2, "ColabSession", SignatureCheckedSession)
    monkeypatch.setattr(CRS2, "_safe_download_files", lambda sess, pairs: [sess.download_file_chunked(r, l) for r, l in pairs])

    def _argv(tag: str) -> list[str]:
        return [
            "--session", "w31a-ringexo-s2",
            "--gpus", "A100,L4",
            "--init-ckpt", str(init_ckpt),
            "--s15-dev04-scores", str(s15_scores),
            "--pack-s2a", str(pack_a),
            "--pack-s2b", str(pack_b),
            "--bundle-dir", str(bundle),
            "--metasci45-dir", str(ms45),
            "--work-dir", str(tmp_path / f"work_{tag}"),
            "--plan-out", str(tmp_path / f"plan_{tag}.json"),
            "--post-alloc-sleep", "0",
        ]

    # Case 1: Full Step A + Step B happy path on L4 (verify L4 cap set to L4_S2_MAX_CU!)
    monkeypatch.setattr(CRS2, "run_local_model_health_cli", lambda p: 0)
    monkeypatch.setattr(CRS2, "check_step_a_to_step_b_gate", lambda rep: (True, ["PASS"]))
    assert CRS2.main(_argv("happy")) == 0
    assert [a for fn, a in calls if fn == "launch_detached"] == [
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_train",
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_eval",
        f"{CRS2.REMOTE_ROOT}/jobs/s2b_train",
        f"{CRS2.REMOTE_ROOT}/jobs/s2b_eval",
    ]
    assert recorded_sess_caps[-1] == CRS2.L4_S2_MAX_CU

    # Case 2: Fail-closed abort when Step-A model_health fails -> stops BEFORE s2a_eval!
    calls.clear()
    monkeypatch.setattr(CRS2, "run_local_model_health_cli", lambda p: 1)
    assert CRS2.main(_argv("fail_s2a_mh")) == 0
    assert [a for fn, a in calls if fn == "launch_detached"] == [f"{CRS2.REMOTE_ROOT}/jobs/s2a_train"]

    # Case 3: Fail-closed abort when Step-A gate fails -> stops BEFORE Step B!
    calls.clear()
    monkeypatch.setattr(CRS2, "run_local_model_health_cli", lambda p: 0)
    monkeypatch.setattr(CRS2, "check_step_a_to_step_b_gate", lambda rep: (False, ["gate fail"]))
    assert CRS2.main(_argv("fail_s2a_gate")) == 0
    assert [a for fn, a in calls if fn == "launch_detached"] == [
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_train",
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_eval",
    ]

    # Case 4: Fail-closed abort when Step-B model_health fails -> stops BEFORE s2b_eval!
    calls.clear()
    monkeypatch.setattr(
        CRS2,
        "run_local_model_health_cli",
        lambda p: 1 if "s2b_fulldata" in p.name else 0,
    )
    monkeypatch.setattr(CRS2, "check_step_a_to_step_b_gate", lambda rep: (True, ["PASS"]))
    assert CRS2.main(_argv("fail_s2b_mh")) == 0
    assert [a for fn, a in calls if fn == "launch_detached"] == [
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_train",
        f"{CRS2.REMOTE_ROOT}/jobs/s2a_eval",
        f"{CRS2.REMOTE_ROOT}/jobs/s2b_train",
    ]


def test_strip_stereo_map_and_compact_csr_peak_merge_bit_exact() -> None:
    smis: list[Any] = ["C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "not_a_smiles", None, float("nan")]
    cmap = INF.strip_stereo_map(smis, n_proc=1)
    assert cmap["C[C@H](O)C(=O)O"] == cmap["C[C@@H](O)C(=O)O"]
    assert cmap["not_a_smiles"] is None
    assert None not in cmap

    rng = np.random.default_rng(19)
    B, S = 8, 2048
    logits = torch.from_numpy(rng.normal(0.0, 2.5, size=(B, S)).astype(np.float32))
    slot_mz = torch.from_numpy(rng.uniform(40.0, 600.0, size=(B, S)).astype(np.float32))
    slot_valid = torch.from_numpy(rng.random(size=(B, S)) < 0.4)
    probs_t = torch.nn.functional.softmax(logits, dim=-1)
    keep_t = slot_valid & (probs_t >= 1e-4) & (slot_mz > 0.0) & torch.isfinite(probs_t) & torch.isfinite(slot_mz)
    rc = keep_t.sum(dim=1).numpy()
    fmz = slot_mz[keep_t].numpy()
    fpr = probs_t[keep_t].numpy()
    off = 0
    for i in range(B):
        rm, rp = INF.merge_predicted_peaks(slot_mz[i].numpy()[slot_valid[i].numpy()], probs_t[i].numpy()[slot_valid[i].numpy()])
        c = int(rc[i])
        gm, gp = (
            INF._merge_peaks_numba(np.ascontiguousarray(fmz[off : off + c], np.float64), np.ascontiguousarray(fpr[off : off + c], np.float64), INF.MERGE_DA, INF.SIMULATED_TOP)
            if c > 0 else (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))
        )
        off += c
        assert np.array_equal(rm, gm)
        assert np.array_equal(rp, gp)
