"""Unit tests & invariant checks for `pipeline/fiora_timstof/` (FIORA-timsTOF v2)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pipeline import model_health
from pipeline.fiora_timstof.chemistry import (
    ADDUCTS,
    CE_KINDS,
    INSTRUMENTS,
    MAX_FRAGS,
    N_CARRIERS,
    N_LOSSES,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    strip_stereo,
)
from pipeline.fiora_timstof.model import (
    BELOW_PRECURSOR_DA,
    TOL_DA,
    TOL_PPM,
    FioraTimsTOFConfig,
    FioraTimsTOFModel,
    collate_graphs,
    compute_model_health,
    compute_spectral_loss,
    load_checkpoint,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.fiora_timstof.scoring import score_candidate_queries


def test_default_v2_config_and_param_budget() -> None:
    """Default v2 config: d=352, 8 GINE layers, 3 Frag Transformer layers, 256 frags, ~16M params."""
    cfg = FioraTimsTOFConfig()
    assert cfg.d_model == 352
    assert cfg.n_struct_layers + cfg.n_cond_layers == 8
    assert cfg.n_frag_layers == 3
    assert cfg.max_frags == 256
    assert cfg.n_carriers == 4 == N_CARRIERS
    assert cfg.n_losses == 28 == N_LOSSES
    model = FioraTimsTOFModel(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 14_500_000 <= n_params <= 17_500_000, f"Unexpected param count: {n_params:,}"


def test_stereo_invariance_chemistry_scoring_and_batch_size() -> None:
    """Stereoisomers must produce bit-for-bit identical graphs & scores (P3 stereo == 0.0),
    and fp32 SDPA must be invariant to batch padding length."""
    pairs = [
        ("C[C@H](O)c1ccc(OC)cc1", "C[C@@H](O)c1ccc(OC)cc1"),
        ("C/C=C/c1ccc(O)c(OC)c1", "C/C=C\\c1ccc(O)c(OC)c1"),
        ("O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "Oc1cc(O)c2c(=O)cc(-c3ccc(O)c(O)c3)oc2c1"),
    ]
    for s1, s2 in pairs:
        assert strip_stereo(s1) == strip_stereo(s2)
        g1 = featurize_molecule(s1)
        g2 = featurize_molecule(s2)
        assert g1 is not None and g2 is not None
        assert g1.canonical_smiles == g2.canonical_smiles
        assert g1.n_atoms == g2.n_atoms and g1.n_frags == g2.n_frags
        np.testing.assert_array_equal(g1.atom_cat, g2.atom_cat)
        np.testing.assert_array_equal(g1.frag_mask_lo, g2.frag_mask_lo)
        np.testing.assert_array_equal(g1.frag_mask_hi, g2.frag_mask_hi)
        np.testing.assert_array_equal(g1.frag_cut_b3, g2.frag_cut_b3)
        np.testing.assert_allclose(g1.frag_mass, g2.frag_mass, atol=0.0, rtol=0.0)

    cfg = FioraTimsTOFConfig(d_model=64, d_frag=64, n_struct_layers=2, n_cond_layers=1, n_frag_layers=2, n_frag_heads=4)
    torch.manual_seed(0)
    model = FioraTimsTOFModel(cfg).eval()
    qmap = {
        "m1": [{
            "mz": [121.0289, 137.0597, 151.0390],
            "inten": [0.4, 1.0, 0.7],
            "precursor_mz": 167.0703,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_class": "timsTOF",
            "ce_ev": [20.0, 40.0, 60.0],
        }]
    }
    res = score_candidate_queries(model, [pairs[0][0], pairs[0][1]], ["m1", "m1"], qmap, device="cpu", n_proc=1)
    assert abs(float(res["hybrid"][0] - res["hybrid"][1])) == 0.0

    # Cross-batch-size invariance in fp32 (small mol alone vs padded alongside large glycoside)
    g_small = featurize_molecule(pairs[0][0])
    g_big = featurize_molecule("O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    assert g_small is not None and g_big is not None and g_big.n_frags > g_small.n_frags
    b1 = collate_graphs([g_small], adducts=[1], instruments=[1], ce_kinds=[2], ce_mins=[20.0], ce_evs=[40.0], ce_maxs=[60.0], ce_knowns=[True])
    b2 = collate_graphs([g_small, g_big], adducts=[1, 1], instruments=[1, 1], ce_kinds=[2, 2], ce_mins=[20.0, 20.0], ce_evs=[40.0, 40.0], ce_maxs=[60.0, 60.0], ce_knowns=[True, True])
    with torch.no_grad():
        o1 = model(b1)
        o2 = model(b2)
    p1 = F.softmax(o1["logits"][0], dim=-1)
    v1 = o1["slot_valid"][0]
    p2 = F.softmax(o2["logits"][0], dim=-1)
    # Valid non-precursor slots of g_small are the first g_small.n_frags * 20 entries; precursor is last entry
    ns = g_small.n_frags * N_CARRIERS * 5
    max_diff = max(
        float((p1[:ns] - p2[:ns]).abs().max().item()),
        float((p1[-1] - p2[-1]).abs().item()),
    )
    assert max_diff < 1e-6, f"Cross-batch padding drift too large: {max_diff}"


def test_p3_blind_exact_zero() -> None:
    """Empty query spectrum must yield exact 0.0 score across all metrics (P3 blind == 0.0)."""
    cfg = FioraTimsTOFConfig(d_model=64, d_frag=64, n_struct_layers=2, n_cond_layers=1, n_frag_layers=2, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg).eval()
    qmap = {
        "m_empty": [{
            "mz": [],
            "inten": [],
            "precursor_mz": 303.050,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_class": "timsTOF",
            "ce_ev": [40.0],
        }]
    }
    res = score_candidate_queries(
        model,
        ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "COc1ccc2c(c1)oc(=O)cc2O"],
        ["m_empty", "m_empty"],
        qmap,
        device="cpu",
        n_proc=1,
    )
    assert np.all(res["hybrid"] == 0.0)
    assert np.all(res["cosine"] == 0.0)
    assert np.all(res["entropy"] == 0.0)


def test_large_polycycle_256_frags_multicut_and_high_bit_mask() -> None:
    """Complex natural products >64 atoms must enumerate >128 & <=256 frags incl. 3-bond multi-cuts."""
    # Glycosylated triterpene (>64 heavy atoms)
    big_smi = "CCCCCCCCCCCCCCCC(=O)OCC(O)COC(=O)CCCCCCCCCCCCCCC(=O)OC1CCC(C)C(O)C1OC2OC(CO)C(O)C(O)C2OC3OC(CO)C(O)C(O)C3O"
    g = featurize_molecule(big_smi)
    assert g is not None
    assert g.n_atoms > 64
    assert 128 < g.n_frags <= MAX_FRAGS
    # Quercetin-3-O-glucoside should produce 3-bond ring+acyclic (deglycosylated RDA) fragments (frag_type == 4)!
    flav_gly = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    g_fg = featurize_molecule(flav_gly)
    assert g_fg is not None
    assert (g_fg.frag_type == 4).any(), "Expected 3-bond ring+acyclic / fused-ring fragments on flavonoid glycoside"
    assert (g_fg.frag_cut_b3 >= 0).any()

    cfg = FioraTimsTOFConfig(d_model=48, d_frag=48, n_struct_layers=2, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg).eval()
    b = collate_graphs([g, g_fg], adducts=[1, 2], instruments=[1, 1], ce_kinds=[2, 1], ce_mins=[20.0, 40.0], ce_evs=[40.0, 40.0], ce_maxs=[60.0, 40.0], ce_knowns=[True, True])
    out = model(b)
    assert torch.isfinite(out["logits"][out["slot_valid"]]).all()


def test_stepped_ce_representation_distinguishes_profiles() -> None:
    """Stepped CE `(min, mean, max, stepped)` must distinguish `[20,50]`, `[20,40,60]`, `[20,40,60,80]`, and single `[40]`."""
    assert ce_features(None) == (0, 0.0, 0.0, 0.0, False)
    assert ce_features([40.0]) == (1, 40.0, 40.0, 40.0, True)
    assert ce_features("40.0") == (1, 40.0, 40.0, 40.0, True)
    assert ce_features("20, 40, 60") == (2, 20.0, 40.0, 60.0, True)
    assert ce_features("20/50 eV") == (2, 20.0, 35.0, 50.0, True)
    assert ce_features([20.0, 50.0]) == (2, 20.0, 35.0, 50.0, True)
    assert ce_features([20.0, 40.0, 60.0]) == (2, 20.0, 40.0, 60.0, True)
    assert ce_features([20.0, 40.0, 60.0, 80.0]) == (2, 20.0, 50.0, 80.0, True)

    torch.manual_seed(7)
    cfg = FioraTimsTOFConfig(d_model=48, d_frag=48, n_struct_layers=1, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg).eval()
    g = featurize_molecule("O=c1cc(-c2ccc(O)c(OC)c2)oc2cc(O)cc(O)c12")
    assert g is not None
    # Same mean=40 eV, different span: [40] single vs [20,40,60] stepped vs [10,40,70] stepped
    b = collate_graphs(
        [g, g, g],
        adducts=[1, 1, 1],
        instruments=[1, 1, 1],
        ce_kinds=[1, 2, 2],
        ce_mins=[40.0, 20.0, 10.0],
        ce_evs=[40.0, 40.0, 40.0],
        ce_maxs=[40.0, 60.0, 70.0],
        ce_knowns=[True, True, True],
    )
    with torch.no_grad():
        out = model(b)
    v = out["slot_valid"][0]
    assert not torch.allclose(out["logits"][0, v], out["logits"][1, v])
    assert not torch.allclose(out["logits"][1, v], out["logits"][2, v])


def test_scatter_loss_matches_dense_reference_and_grads() -> None:
    """Fast `scatter_add` dual-metric loss must match dense `bmm` reference on BOTH value and gradients."""
    torch.manual_seed(11)
    B, K, T = 4, 40, 12
    logits_base = torch.randn(B, K, requires_grad=True)
    slot_mz = torch.linspace(60.0, 310.0, K).unsqueeze(0).expand(B, K).clone()
    slot_valid = torch.ones(B, K, dtype=torch.bool)
    slot_valid[:, -3:] = False
    slot_valid[:, -1] = True  # precursor slot
    prec_mz = torch.full((B,), 310.0)
    # Put true peaks right near several slots (including degenerate slots within 0.005 Da!)
    slot_mz[:, 5] = slot_mz[:, 4] + 0.002
    true_mz = torch.zeros(B, T)
    true_int = torch.zeros(B, T)
    true_valid = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        picks = [2, 4, 8, 12, 18, 25, 39]
        for ti, ki in enumerate(picks):
            true_mz[b, ti] = slot_mz[b, ki] + 0.001
            true_int[b, ti] = float(len(picks) - ti)
            true_valid[b, ti] = True

    out_fast = {"logits": logits_base, "slot_mz": slot_mz, "slot_valid": slot_valid, "prec_mz": prec_mz}
    loss_fast, m_fast = compute_spectral_loss(out_fast, true_mz, true_int, true_valid)
    loss_fast.backward()
    grad_fast = logits_base.grad.detach().clone()

    # Independent dense reference calculation
    logits_ref = logits_base.detach().clone().requires_grad_(True)
    cut = prec_mz - BELOW_PRECURSOR_DA
    tol = torch.clamp(true_mz * (TOL_PPM * 1e-6), min=TOL_DA)
    diff = torch.abs(true_mz.unsqueeze(2) - slot_mz.unsqueeze(1))
    ln4 = math.log(4.0)

    def _ref_view(p, y_raw, y_val, s_val):
        y = (y_raw * y_val.float())
        y = y / y.sum(dim=1, keepdim=True).clamp_min(1e-8)
        in_tol = (diff <= tol.unsqueeze(2)) & y_val.unsqueeze(2) & s_val.unsqueeze(1)
        md, arg = torch.where(in_tol, diff, torch.full_like(diff, 1e6)).min(dim=1)
        hm = md < 1e5
        t_idx = torch.arange(T).view(1, T, 1)
        A = ((arg.unsqueeze(1) == t_idx) & hm.unsqueeze(1)).float()
        pm = torch.bmm(A, p.unsqueeze(-1)).squeeze(-1)
        cs = torch.where(y_val, torch.sqrt(pm.clamp_min(0.0) + 1e-7) * torch.sqrt(y.clamp_min(0.0)), torch.zeros_like(y)).sum(1).clamp(0, 1)
        a = pm.clamp_min(1e-7); bv = y.clamp_min(1e-7); ab = a + bv
        g = torch.where(y_val & (pm > 0.0), ab * torch.log(ab) - a * torch.log(a) - bv * torch.log(bv), torch.zeros_like(a))
        ent = (g.sum(1) / ln4).clamp(0, 1)
        return 0.5 * (1.0 - cs) + 0.5 * (1.0 - ent)

    l_full = _ref_view(F.softmax(logits_ref, dim=-1), true_int, true_valid, slot_valid)
    tf_m = true_valid & (true_mz <= cut.unsqueeze(1))
    sf_m = slot_valid & (slot_mz <= cut.unsqueeze(1))
    l_frag = _ref_view(F.softmax(logits_ref.masked_fill(~sf_m, -1e9), dim=-1), true_int, tf_m, sf_m)
    loss_ref = (0.85 * l_frag + 0.15 * l_full).mean()
    loss_ref.backward()
    grad_ref = logits_ref.grad.detach().clone()

    assert abs(float(loss_fast.item() - loss_ref.item())) < 1e-6
    assert float((grad_fast - grad_ref).abs().max().item()) < 1e-6


def test_conditioning_embeddings_gradient_flow_all_tokens() -> None:
    """Every conditioning embedding (all 11 adducts incl. unknown, 5 instruments incl. unknown,
    3 CE kinds incl. missing, and continuous stepped CE MLP) MUST have non-zero gradient flow."""
    torch.manual_seed(42)
    cfg = FioraTimsTOFConfig(d_model=64, d_frag=64, n_struct_layers=2, n_cond_layers=1, n_frag_layers=2, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg).train()

    smis = [
        "O=c1cc(-c2ccc(O)c(OC)c2)oc2cc(O)cc(O)c12",
        "COc1ccc(/C=C/C(=O)O)cc1O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1CCC[C@H]1c2cccnc2",
    ]
    graphs_base = [featurize_molecule(s) for s in smis]
    assert all(g is not None for g in graphs_base)

    B = len(ADDUCTS)  # 11
    graphs = [graphs_base[i % len(graphs_base)] for i in range(B)]
    adducts = list(range(len(ADDUCTS)))
    instruments = [i % len(INSTRUMENTS) for i in range(B)]
    ce_kinds = [i % len(CE_KINDS) for i in range(B)]
    ce_mins = [0.0 if ck == 0 else (20.0 if ck == 2 else 20.0 + 10.0 * (i % 4)) for i, ck in enumerate(ce_kinds)]
    ce_evs = [0.0 if ck == 0 else (40.0 if ck == 2 else 20.0 + 10.0 * (i % 4)) for i, ck in enumerate(ce_kinds)]
    ce_maxs = [0.0 if ck == 0 else (60.0 if ck == 2 else 20.0 + 10.0 * (i % 4)) for i, ck in enumerate(ce_kinds)]
    ce_knowns = [ck > 0 for ck in ce_kinds]

    batch = collate_graphs(
        graphs,
        adducts=adducts,
        instruments=instruments,
        ce_kinds=ce_kinds,
        ce_mins=ce_mins,
        ce_evs=ce_evs,
        ce_maxs=ce_maxs,
        ce_knowns=ce_knowns,
    )
    out = model(batch)
    slot_mz = out["slot_mz"].detach()
    slot_valid = out["slot_valid"].detach()
    true_mz = torch.zeros((B, 6), dtype=torch.float32)
    true_int = torch.zeros((B, 6), dtype=torch.float32)
    true_valid = torch.zeros((B, 6), dtype=torch.bool)
    for i in range(B):
        v_idx = torch.nonzero(slot_valid[i], as_tuple=False).squeeze(-1)
        pick = v_idx[: min(6, len(v_idx))]
        true_mz[i, : len(pick)] = slot_mz[i, pick]
        true_int[i, : len(pick)] = torch.linspace(1.0, 0.2, len(pick))
        true_valid[i, : len(pick)] = True

    loss, _m = compute_spectral_loss(out, true_mz, true_int, true_valid)
    loss.backward()

    add_g = model.cond_enc.adduct_emb.weight.grad
    assert add_g is not None and (add_g.norm(dim=-1) > 0).all(), "missing adduct_emb gradient!"
    inst_g = model.cond_enc.instrument_emb.weight.grad
    assert inst_g is not None and (inst_g.norm(dim=-1) > 0).all(), "missing instrument_emb gradient!"
    cek_g = model.cond_enc.ce_kind_emb.weight.grad
    assert cek_g is not None and (cek_g.norm(dim=-1) > 0).all(), "missing ce_kind_emb gradient!"
    for name, p in model.cond_enc.ce_cont_mlp.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"zero grad in ce_cont_mlp.{name}"


def test_adduct_inference_checkpoint_roundtrip_and_cpu_smoke_health(tmp_path: Path) -> None:
    """Verify adduct inference, real mini-SGD CPU training smoke -> model_health PASS, and checkpoint roundtrip."""
    g = featurize_molecule("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")  # quercetin, M = 302.04265
    assert g is not None
    assert infer_adduct_from_precursor(g.mol_mass, g.mol_mass + 1.007276) == adduct_id("[M+H]+")
    assert infer_adduct_from_precursor(g.mol_mass, g.mol_mass - 1.007276) == adduct_id("[M-H]-")
    assert infer_adduct_from_precursor(g.mol_mass, g.mol_mass + 22.98922) == adduct_id("[M+Na]+")
    assert infer_adduct_from_precursor(g.mol_mass, g.mol_mass + 44.99820) == adduct_id("[M+CH2O2-H]-")
    assert instrument_id("timsTOF") == 1
    assert instrument_id("Orbitrap") == 2
    assert instrument_id("LC-ESI-QTOF") == 3

    torch.manual_seed(0)
    cfg = FioraTimsTOFConfig(d_model=48, d_frag=48, n_struct_layers=2, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4)
    model = FioraTimsTOFModel(cfg).train()
    snap = snapshot_init_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
    # Real mini-SGD steps covering all conditioning embeddings
    B = len(ADDUCTS)
    graphs = [g] * B
    adducts = list(range(B))
    instruments = [i % len(INSTRUMENTS) for i in range(B)]
    ce_kinds = [i % len(CE_KINDS) for i in range(B)]
    ce_mins = [0.0 if ck == 0 else 20.0 for ck in ce_kinds]
    ce_evs = [0.0 if ck == 0 else 40.0 for ck in ce_kinds]
    ce_maxs = [0.0 if ck == 0 else (60.0 if ck == 2 else 40.0) for ck in ce_kinds]
    ce_knowns = [ck > 0 for ck in ce_kinds]
    batch = collate_graphs(
        graphs, adducts=adducts, instruments=instruments, ce_kinds=ce_kinds,
        ce_mins=ce_mins, ce_evs=ce_evs, ce_maxs=ce_maxs, ce_knowns=ce_knowns,
    )
    with torch.no_grad():
        o0 = model(batch)
        true_mz = torch.zeros((B, 8), dtype=torch.float32)
        true_int = torch.zeros((B, 8), dtype=torch.float32)
        true_valid = torch.zeros((B, 8), dtype=torch.bool)
        for i in range(B):
            v_idx = torch.nonzero(o0["slot_valid"][i], as_tuple=False).squeeze(-1)
            pick = v_idx[: min(8, len(v_idx))]
            true_mz[i, : len(pick)] = o0["slot_mz"][i, pick]
            true_int[i, : len(pick)] = torch.linspace(1.0, 0.1, len(pick))
            true_valid[i, : len(pick)] = True
    for _ in range(5):
        opt.zero_grad()
        loss, _ = compute_spectral_loss(model(batch), true_mz, true_int, true_valid)
        loss.backward()
        opt.step()

    health = compute_model_health(model, snap)
    assert model_health.check_record(health) == [], f"model_health failed: {model_health.check_record(health)}"
    for grp, norms in health["conditioning_norms"].items():
        for tok, nrm in norms.items():
            assert nrm > 0.0, f"Zero norm on {grp}.{tok}"

    ckpt_p = save_checkpoint(tmp_path / "test.pt", model, optimizer_state=opt.state_dict(), init_snap=snap, meta={"epoch": 1})
    raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    assert "init_snap" in raw_ckpt and "optimizer_state_dict" in raw_ckpt
    rec_p = tmp_path / "test.record.json"
    rec_p.write_text(json.dumps(health))
    assert model_health.main([str(rec_p)]) == 0
    loaded, meta = load_checkpoint(ckpt_p, device="cpu")
    assert meta["epoch"] == 1
    assert sum(p.numel() for p in loaded.parameters()) == sum(p.numel() for p in model.parameters())


def test_resume_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    """Passing a nonexistent --resume path must fail loudly rather than silently restarting from epoch 0."""
    from pipeline.fiora_timstof.train import train as run_train

    # Build a tiny 2-mol pack in tmp_path
    import pyarrow as pa
    import pyarrow.parquet as pq

    mols = pa.table({
        "mol_idx": [0, 1],
        "canonical_smiles": ["CCO", "c1ccccc1O"],
        "is_val": [False, True],
    })
    pq.write_table(mols, tmp_path / "molecules.parquet")
    np.savez(
        tmp_path / "spectra.npz",
        peak_ptr=np.array([0, 2, 4], dtype=np.int64),
        peak_mz=np.array([31.0, 45.0, 65.0, 95.0], dtype=np.float32),
        peak_int=np.array([0.5, 1.0, 0.4, 1.0], dtype=np.float16),
        mol_idx=np.array([0, 1], dtype=np.int32),
        adduct=np.array([1, 1], dtype=np.int8),
        instrument=np.array([1, 1], dtype=np.int8),
        ce_kind=np.array([1, 1], dtype=np.int8),
        ce_min=np.array([40.0, 40.0], dtype=np.float32),
        ce_ev=np.array([40.0, 40.0], dtype=np.float32),
        ce_max=np.array([40.0, 40.0], dtype=np.float32),
        ce_known=np.array([True, True], dtype=np.bool_),
        prec_mz=np.array([47.049, 95.049], dtype=np.float32),
        is_e180=np.array([False, False], dtype=np.bool_),
        is_timstof_np=np.array([True, True], dtype=np.bool_),
        is_val=np.array([False, True], dtype=np.bool_),
    )
    with pytest.raises(FileNotFoundError):
        run_train(tmp_path, tmp_path / "out", epochs=1, resume_ckpt=tmp_path / "does_not_exist.pt", device_str="cpu", n_proc=1)


def test_scoring_parity_with_simulated_py() -> None:
    """Our Numba cosine & entropy kernels must match `pipeline/isomer_rank/simulated.py` to < 1e-12."""
    from pipeline.fiora_timstof.scoring import prep_query_peaks, score_spectrum_pair
    from pipeline.isomer_rank import simulated as SIM

    rng = np.random.default_rng(123)
    mmz = np.sort(rng.uniform(60.0, 290.0, 25))
    mit = rng.uniform(0.02, 1.0, 25)
    pmz = 303.05
    smz = np.sort(np.concatenate([mmz[:12] + rng.normal(0.0, 0.002, 12), rng.uniform(60.0, 295.0, 20)]))
    sit = rng.uniform(0.01, 1.0, len(smz))

    p_ref = SIM.peaks_of(mmz, mit, pmz, "[M+H]+")
    p_new = prep_query_peaks(mmz, mit, pmz)
    assert p_ref is not None and p_new is not None
    cut_r, mz_r, w_r = p_ref
    mz_n, it_n, cut_n = p_new
    assert abs(cut_r - cut_n) < 1e-12
    np.testing.assert_allclose(mz_r, mz_n, atol=1e-12)

    cos_r = SIM.cosine(cut_r, mz_r, w_r, smz, sit)
    ent_r = SIM.entropy_similarity(cut_r, mz_r, w_r, smz, sit)
    cos_n, ent_n, hyb_n = score_spectrum_pair(mz_n, it_n, cut_n, smz, sit)
    assert abs(cos_r - cos_n) < 1e-12
    assert abs(ent_r - ent_n) < 1e-12
    assert abs(0.5 * (cos_r + ent_r) - hyb_n) < 1e-12


def test_fiora_v2_config_options_default_off_and_validation() -> None:
    """All 4 FIORA v2 options are default-OFF, validate cross-option rules, and load cleanly in w18b_0494_fiora_v2."""
    from pipeline import config as CFG

    specs = {s.key: s for s in CFG.OPTION_SPECS}
    assert specs["fiora_v2_checkpoint"].default is None
    assert specs["fiora_v2_weight"].default == 0.0
    assert specs["fiora_v2_metric"].default == "entropy"
    assert specs["fiora_v2_max_spectra"].default == 16

    # Cross-option guards fail fast
    with pytest.raises(ValueError, match="fiora_v2_checkpoint"):
        CFG.PipelineConfig(fiora_v2_weight=0.15).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="spectral_combiner_v2"):
        CFG.PipelineConfig(fiora_v2_checkpoint="x.pt", fiora_v2_weight=0.15).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="fiora_v2_checkpoint"):
        CFG.PipelineConfig(fiora_v2_metric="hybrid").validate(resolve_paths=False)
    with pytest.raises(ValueError, match="fiora_v2_checkpoint"):
        CFG.PipelineConfig(fiora_v2_max_spectra=8).validate(resolve_paths=False)
    with pytest.raises(ValueError):
        CFG.PipelineConfig(fiora_v2_checkpoint="x.pt", fiora_v2_weight=-0.1).validate(resolve_paths=False)
    with pytest.raises(ValueError):
        CFG.PipelineConfig(fiora_v2_checkpoint="x.pt", fiora_v2_weight=1.5).validate(resolve_paths=False)

    # Candidate profile loads cleanly in both local and Kaggle modes
    loc = CFG.PipelineConfig.from_profile("w18b_0494_fiora_v2", kaggle_mode=False)
    kag = CFG.PipelineConfig.from_profile("w18b_0494_fiora_v2", kaggle_mode=True)
    assert loc.fiora_v2_weight == 0.15 and loc.fiora_v2_metric == "entropy" and loc.fiora_v2_max_spectra == 16
    assert kag.fiora_v2_checkpoint == "fiora_timstof_best.pt" and kag.fiora_v2_weight == 0.15


def test_prod_blend_variance_lock_backfill_and_noop() -> None:
    """`blend_fiora_into_glacier_slot` preserves exact (mean, std) per mol (stdR==1.0), backfills NaN, and is exact no-op at alpha=0."""
    from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot

    # 3 molecules: mol 0 normal (4 cands, 3 shortlist), mol 1 GLACIER-absent Na/K backfill, mol 2 blind FIORA (constant)
    mol = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    short = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9], dtype=np.int64)  # row 3 is outside shortlist
    gl = np.array([0.80, 0.40, 0.20, 0.99, np.nan, np.nan, np.nan, 0.70, 0.50, 0.10], dtype=np.float64)
    fi = np.array([0.30, 0.90, 0.10, 0.10, 0.65, 0.25, 0.10, 0.0, 0.0, 0.0], dtype=np.float64)

    # alpha=0 is bit-exact no-op
    out0, st0 = blend_fiora_into_glacier_slot(gl, fi, mol, short, 3, 0.0)
    np.testing.assert_array_equal(out0, gl)
    assert st0["n_blended"] == 0 and st0["n_backfilled"] == 0

    # alpha=0.15: exact mean/std preservation on mol 0, NaN backfill on mol 1, untouched on mol 2 & non-shortlist row 3
    out1, st1 = blend_fiora_into_glacier_slot(gl, fi, mol, short, 3, 0.15, fill_na_k=True)
    assert st1 == {"n_blended": 1, "n_backfilled": 1, "n_skipped": 1}
    assert out1[3] == gl[3]  # non-shortlist untouched
    assert abs(float(np.mean(out1[:3])) - float(np.mean(gl[:3]))) < 1e-12
    assert abs(float(np.std(out1[:3])) - float(np.std(gl[:3]))) < 1e-12
    assert not np.allclose(out1[:3], gl[:3])  # actually blended
    np.testing.assert_allclose(out1[4:7], fi[4:7], atol=1e-12)  # GLACIER-absent backfilled
    np.testing.assert_array_equal(out1[7:10], gl[7:10])  # blind FIORA skipped cleanly

    # fill_na_k=False leaves mol 1 NaN
    out2, st2 = blend_fiora_into_glacier_slot(gl, fi, mol, short, 3, 0.15, fill_na_k=False)
    assert st2 == {"n_blended": 1, "n_backfilled": 0, "n_skipped": 2}
    assert np.all(np.isnan(out2[4:7]))


def test_prod_apply_fiora_v2_forward_slot_e2e_stereo_and_blind(tmp_path: Path) -> None:
    """End-to-end `apply_fiora_v2_forward_slot` matches exact P3 stereo & blind invariants on synthetic parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.fiora_timstof.model import FioraTimsTOFConfig, FioraTimsTOFModel, save_checkpoint
    from pipeline.fiora_timstof.prod_scorer import apply_fiora_v2_forward_slot

    torch.manual_seed(17)
    cfg = FioraTimsTOFConfig(d_model=48, d_frag=48, n_struct_layers=2, n_cond_layers=1, n_frag_layers=1, n_frag_heads=4, max_frags=64)
    model = FioraTimsTOFModel(cfg)
    ckpt = tmp_path / "tiny_fiora.pt"
    save_checkpoint(ckpt, model, meta={"epoch": 1, "global_step": 1})

    smis_r = ["C[C@H](O)c1ccccc1", "CC(=O)c1ccccc1", "Cc1ccc(O)cc1"]
    smis_s = ["C[C@@H](O)c1ccccc1", "CC(=O)c1ccccc1", "Cc1ccc(O)cc1"]
    cand_r = tmp_path / "cand_r.parquet"
    cand_s = tmp_path / "cand_s.parquet"
    pq.write_table(pa.table({"smiles": smis_r}), cand_r)
    pq.write_table(pa.table({"smiles": smis_s}), cand_s)

    spec_p = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m0"],
        "spectrum_id": ["s0"],
        "ms2_mzs": [[77.0386, 105.0335, 119.0491]],
        "ms2_normalized_intensities": [[0.4, 1.0, 0.6]],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "instrument_type": ["timsTOF"],
        "precursor_mz": [123.0804],
        "collision_energy_ev": [[20.0, 40.0]],
    }), spec_p)

    spec_blind = tmp_path / "spectra_blind.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m0"],
        "spectrum_id": ["s0"],
        "ms2_mzs": [[]],
        "ms2_normalized_intensities": [[]],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "instrument_type": ["timsTOF"],
        "precursor_mz": [123.0804],
        "collision_energy_ev": [[20.0]],
    }), spec_blind)

    def _loader(p: Path, rows_arr: np.ndarray) -> np.ndarray:
        col = pq.read_table(p, columns=["smiles"]).column("smiles").to_pylist()
        return np.array([col[int(i)] for i in rows_arr], dtype=object)

    mol = np.array([0, 0, 0], dtype=np.int64)
    rows = np.array([0, 1, 2], dtype=np.int64)
    short = np.array([0, 1, 2], dtype=np.int64)
    gl = np.array([0.8, 0.5, 0.2], dtype=np.float64)

    out_r, info_r = apply_fiora_v2_forward_slot(
        candidates=cand_r, spectra=spec_p, molecules=["m0"], mol=mol, rows=rows, short=short,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ckpt, weight=0.15, metric="entropy",
        max_spectra=16, processes=1,
    )
    out_s, _ = apply_fiora_v2_forward_slot(
        candidates=cand_s, spectra=spec_p, molecules=["m0"], mol=mol, rows=rows, short=short,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ckpt, weight=0.15, metric="entropy",
        max_spectra=16, processes=1,
    )
    out_b, info_b = apply_fiora_v2_forward_slot(
        candidates=cand_r, spectra=spec_blind, molecules=["m0"], mol=mol, rows=rows, short=short,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ckpt, weight=0.15, metric="entropy",
        max_spectra=16, processes=1,
    )
    assert info_r["active"] and info_r["n_scored_rows"] == 3
    np.testing.assert_array_equal(out_r, out_s)  # exact P3 stereo == 0.0
    np.testing.assert_array_equal(out_b, gl)     # exact P3 blind == 0.0 (zero perturbation)
    assert info_b["n_scored_rows"] == 0 and info_b["n_blended"] == 0


def test_fiora_v2_kaggle_bundle_and_lse_profile(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    pcfg_lse = CFG.PipelineConfig.from_profile("w18_0500_lse_fiora_v2", kaggle_mode=True)
    assert pcfg_lse.multispec_pool_mode == "lse_v1"
    assert pcfg_lse.fiora_v2_checkpoint == "fiora_timstof_best.pt"
    assert pcfg_lse.fiora_v2_weight == pytest.approx(0.14)
    assert pcfg_lse.fiora_v2_metric == "hybrid"
    assert pcfg_lse.fiora_v2_max_spectra == 16

    fake_ckpt = tmp_path / "fiora_timstof_best.pt"
    fake_ckpt.write_bytes(b"ok")
    assert KU.fiora_v2_bundle_files(SimpleNamespace(fiora_v2_checkpoint=str(fake_ckpt))) == [
        f"{fake_ckpt}:fiora_timstof_best.pt"
    ]
    assert KU.fiora_v2_bundle_files(SimpleNamespace(fiora_v2_checkpoint=None)) == []
    with pytest.raises(SystemExit, match="fiora_v2_checkpoint file does not exist"):
        KU.fiora_v2_bundle_files(SimpleNamespace(fiora_v2_checkpoint=str(tmp_path / "missing.pt")))


