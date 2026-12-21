"""Fast unit tests & invariant checks for `pipeline/fiora_g3/` (FIORA-Graphormer v3)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from pipeline import model_health
from pipeline.fiora_g3.chemistry import (
    ADDUCT_CARRIER_OFFSETS,
    ADDUCT_CARRIER_REQ,
    ADDUCT_POLARITY,
    ADDUCT_PREC_OFFSET,
    ADDUCTS,
    CE_KINDS,
    INSTRUMENTS,
    MAX_FRAGS,
    N_CARRIERS,
    N_H_SHIFTS,
    N_LOSSES,
    POLARITIES,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    strip_stereo,
)
from pipeline.fiora_g3.model import (
    BELOW_PRECURSOR_DA,
    TOL_DA,
    TOL_PPM,
    TRACKED_MODULES,
    FioraG3Config,
    FioraG3Model,
    _iter_tracked_params,
    collate_graphs,
    compute_spectral_loss,
    load_checkpoint,
    save_checkpoint,
)
from pipeline.fiora_g3.scoring import score_candidate_queries
from pipeline.fiora_g3.train import _sample_epoch_indices, train


def _tiny_cfg(**over) -> FioraG3Config:
    kw = dict(
        d_model=48,
        d_edge=24,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_film=16,
        d_frag=48,
        n_frag_layers=2,
        n_frag_heads=4,
        d_frag_ff=64,
        dropout=0.0,
        max_frags=64,
    )
    kw.update(over)
    return FioraG3Config(**kw)


def test_default_config_param_budget_and_100pct_tracked_modules() -> None:
    """Default FIORA-Graphormer v3 must sit in 26-32M params and track 100% of parameter tensors."""
    cfg = FioraG3Config()
    assert cfg.max_frags == MAX_FRAGS == 384
    assert cfg.n_carriers == N_CARRIERS == 6
    assert cfg.n_losses == N_LOSSES == 36
    assert cfg.n_layers == 8
    assert cfg.n_frag_layers == 4
    model = FioraG3Model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 26_000_000 <= n_params <= 32_000_000, f"Unexpected param count: {n_params:,}"

    tracked_ids = [id(p) for mod in TRACKED_MODULES for _, p in _iter_tracked_params(model, mod)]
    all_ids = [id(p) for p in model.parameters()]
    assert len(tracked_ids) == len(set(tracked_ids)), "Duplicate parameters in TRACKED_MODULES!"
    assert set(tracked_ids) == set(all_ids), "Missing parameters from TRACKED_MODULES!"


def test_stereo_invariance_chemistry_scoring_and_batch_padding() -> None:
    """Stereoisomers must yield bit-for-bit identical graphs & scores (`P3 stereo == 0.0`),
    and fp32 Graphormer + FragTransformer must be invariant to batch padding length."""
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
        assert g1.n_atoms == g2.n_atoms and g1.n_bonds == g2.n_bonds and g1.n_frags == g2.n_frags
        np.testing.assert_array_equal(g1.atom_cat, g2.atom_cat)
        np.testing.assert_allclose(g1.atom_cont, g2.atom_cont, atol=0.0, rtol=0.0)
        np.testing.assert_array_equal(g1.bond_cat, g2.bond_cat)
        np.testing.assert_array_equal(g1.spd, g2.spd)
        np.testing.assert_array_equal(g1.frag_mask_lo, g2.frag_mask_lo)
        np.testing.assert_array_equal(g1.frag_mask_hi, g2.frag_mask_hi)
        np.testing.assert_allclose(g1.frag_mass, g2.frag_mass, atol=0.0, rtol=0.0)

    torch.manual_seed(0)
    model = FioraG3Model(_tiny_cfg()).eval()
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
    res = score_candidate_queries(
        model, [pairs[0][0], pairs[0][1]], ["m1", "m1"], qmap, device="cpu", n_proc=1
    )
    assert abs(float(res["hybrid"][0] - res["hybrid"][1])) == 0.0
    assert abs(float(res["entropy"][0] - res["entropy"][1])) == 0.0

    # Cross-batch padding invariance in fp32 (small molecule alone vs padded alongside large flavonoid glycoside)
    g_small = featurize_molecule(pairs[0][0], max_frags=64)
    g_big = featurize_molecule("O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", max_frags=64)
    assert g_small is not None and g_big is not None and g_big.n_atoms > g_small.n_atoms
    b1 = collate_graphs([g_small], adducts=[1], instruments=[1], ce_kinds=[2], ce_mins=[20.0], ce_evs=[40.0], ce_maxs=[60.0], ce_knowns=[True])
    b2 = collate_graphs([g_small, g_big], adducts=[1, 1], instruments=[1, 1], ce_kinds=[2, 2], ce_mins=[20.0, 20.0], ce_evs=[40.0, 40.0], ce_maxs=[60.0, 60.0], ce_knowns=[True, True])
    with torch.no_grad():
        o1 = model(b1)
        o2 = model(b2)
        p1 = F.softmax(o1["logits"][0], dim=-1)
        p2 = F.softmax(o2["logits"][0], dim=-1)
        n_s = g_small.n_frags * N_CARRIERS * N_H_SHIFTS
        # Compare valid cleavage slots + precursor slot (last slot)
        assert float((p1[:n_s] - p2[:n_s]).abs().max().item()) < 1e-5
        assert float((p1[-1] - p2[-1]).abs().item()) < 1e-5


def test_p3_blind_exact_zero() -> None:
    """Empty query spectra must yield exact 0.0 score across all metrics (`P3 blind == 0.0`)."""
    model = FioraG3Model(_tiny_cfg()).eval()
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
    for k in ("hybrid", "cosine", "entropy"):
        assert np.all(res[k] == 0.0), f"{k} was non-zero on blind query"


def test_six_carrier_element_validity_masks() -> None:
    """Verify strict per-fragment elemental composition masking on all 6 carrier channels:
    `-NH3` disabled when N==0, `-CH3OH` disabled when O==0 or H<4, `-CO` disabled when O==0."""
    model = FioraG3Model(_tiny_cfg()).eval()
    # Pure hydrocarbon (C8H18): O==0, N==0 -> -H2O, -CO, -CO2, -2H2O, -CH3OH, -NH3 must ALL be masked out!
    g_hc = featurize_molecule("CCCCCCCC", max_frags=64)
    # Primary amine (C4H11N): N==1, O==0 -> -NH3 allowed on N-bearing fragments, -H2O/-CO/-CO2 masked out!
    g_am = featurize_molecule("CCCCN", max_frags=64)
    # Methoxy-phenol (C7H8O2): O==2, N==0 -> -CH3OH allowed in [M-H]- on O-bearing H>=4 fragments!
    g_mp = featurize_molecule("COc1ccc(O)cc1", max_frags=64)
    assert g_hc is not None and g_am is not None and g_mp is not None

    with torch.no_grad():
        # [M+H]+ (aid=1): carriers = [+H(0), -H2O(1), -CO(2), -CO2(4), -2H2O(3), -NH3(6)]
        b_hc = collate_graphs([g_hc], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[40.0], ce_knowns=[True])
        sv_hc = model(b_hc)["slot_valid"][0, :-1].view(g_hc.n_frags, N_CARRIERS, N_H_SHIFTS)
        # Carriers 1..5 all require O or N -> strictly False on pure hydrocarbon!
        assert not bool(sv_hc[:, 1:, :].any())
        assert bool(sv_hc[:, 0, :].any())

        # [M+H]+ on amine (C4H11N): carrier 5 (-NH3) active ONLY on fragments with N>=1 & H>=3
        b_am = collate_graphs([g_am], adducts=[1], instruments=[1], ce_kinds=[1], ce_evs=[40.0], ce_knowns=[True])
        sv_am = model(b_am)["slot_valid"][0, :-1].view(g_am.n_frags, N_CARRIERS, N_H_SHIFTS)
        fN = g_am.frag_elem[:, 3]
        fH = g_am.frag_elem[:, 1]
        for fi in range(g_am.n_frags):
            if g_am.frag_type[fi] == 3 or fN[fi] < 1 or fH[fi] < 3:
                assert not bool(sv_am[fi, 5, :].any()), f"Unphysical -NH3 allowed on frag {fi}"

        # [M-H]- (aid=2) on methoxy-phenol: carrier 5 (-CH3OH) requires C>=1, O>=1, H>=4
        b_mp = collate_graphs([g_mp], adducts=[2], instruments=[1], ce_kinds=[1], ce_evs=[40.0], ce_knowns=[True])
        sv_mp = model(b_mp)["slot_valid"][0, :-1].view(g_mp.n_frags, N_CARRIERS, N_H_SHIFTS)
        assert bool(sv_mp[:, 5, :].any()), "Expected valid -CH3OH slots on methoxyphenol in [M-H]-"
        for fi in range(g_mp.n_frags):
            fC_i, fH_i, fO_i = int(g_mp.frag_elem[fi, 0]), int(g_mp.frag_elem[fi, 1]), int(g_mp.frag_elem[fi, 2])
            if g_mp.frag_type[fi] == 3 or fC_i < 1 or fO_i < 1 or fH_i < 4:
                assert not bool(sv_mp[fi, 5, :].any()), f"Unphysical -CH3OH allowed on frag {fi}"


def test_conditioning_gradient_flow_all_embeddings() -> None:
    """Every conditioning embedding (`adduct`, `instrument`, `ce_kind`, `polarity`, `ce_cont_mlp`, `proj`),
    every vocabulary row (including `unknown`/`missing`), plus `spd_bias`, `virtual_node`, and
    `frag_pool_gate` must receive non-zero gradients."""
    torch.manual_seed(3)
    model = FioraG3Model(_tiny_cfg())
    g = featurize_molecule("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", max_frags=64)
    assert g is not None

    B = len(ADDUCTS)
    adducts = list(range(B))
    instruments = [i % len(INSTRUMENTS) for i in range(B)]
    ce_kinds = [i % len(CE_KINDS) for i in range(B)]
    ce_mins = [0.0 if ck == 0 else (40.0 if ck == 1 else 20.0) for ck in ce_kinds]
    ce_evs = [0.0 if ck == 0 else 40.0 for ck in ce_kinds]
    ce_maxs = [0.0 if ck == 0 else (40.0 if ck == 1 else 60.0) for ck in ce_kinds]
    ce_knowns = [ck != 0 for ck in ce_kinds]
    polarities = [int(ADDUCT_POLARITY[a]) for a in adducts]

    batch = collate_graphs(
        [g] * B,
        adducts=adducts,
        instruments=instruments,
        ce_kinds=ce_kinds,
        ce_mins=ce_mins,
        ce_evs=ce_evs,
        ce_maxs=ce_maxs,
        ce_knowns=ce_knowns,
        polarities=polarities,
    )
    out = model(batch)
    # Pick 3 actual valid fragment slot m/z values per sample so every row matches real peaks
    tmz_list = []
    for i in range(B):
        valid_mzs = out["slot_mz"][i][out["slot_valid"][i] & (out["slot_mz"][i] <= out["prec_mz"][i] - 1.5)]
        picks = valid_mzs[:3]
        tmz_list.append(picks.detach())
    tmz = torch.stack(tmz_list, dim=0)
    tint = torch.tensor([[0.6, 1.0, 0.4]] * B, dtype=torch.float32)
    tval = torch.ones((B, 3), dtype=torch.bool)
    loss, _ = compute_spectral_loss(out, tmz, tint, tval)
    loss.backward()

    for emb_name, emb in (
        ("adduct_emb", model.cond_enc.adduct_emb),
        ("instrument_emb", model.cond_enc.instrument_emb),
        ("ce_kind_emb", model.cond_enc.ce_kind_emb),
        ("polarity_emb", model.cond_enc.polarity_emb),
    ):
        assert emb.weight.grad is not None, f"{emb_name} has None grad"
        row_norms = emb.weight.grad.norm(dim=-1)
        assert (row_norms > 0.0).all(), f"{emb_name} has zero-grad rows: {row_norms.tolist()}"

    for name, p in model.cond_enc.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"cond_enc.{name} zero grad"
    assert model.virtual_node.grad is not None and float(model.virtual_node.grad.abs().sum().item()) > 0.0
    assert model.spd_bias.weight.grad is not None and float(model.spd_bias.weight.grad.abs().sum().item()) > 0.0
    for name, p in model.frag_pool_gate.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"frag_pool_gate.{name} zero grad"


def test_chunked_scatter_loss_matches_dense_reference_and_grads() -> None:
    """Chunked scatter-accelerated dual loss must match an independent dense `[B, T, K]` reference
    on BOTH loss value and exact gradients (including chunking across `match_chunk_size=2`)."""
    torch.manual_seed(17)
    B, K, T = 5, 64, 6
    logits_base = torch.randn(B, K, requires_grad=True)
    prec_mz = torch.tensor([300.0, 250.0, 400.0, 180.0, 350.0], dtype=torch.float32)
    slot_mz = torch.linspace(60.0, 290.0, K).unsqueeze(0).expand(B, K).clone()
    slot_mz[:, -1] = prec_mz
    slot_valid = torch.ones((B, K), dtype=torch.bool)
    slot_valid[:, 5] = False

    true_mz = torch.stack([
        slot_mz[i, torch.tensor([2, 10, 20, 30, 40, K - 1])] + torch.tensor([0.002, -0.003, 0.001, 0.004, -0.001, 0.0])
        for i in range(B)
    ])
    true_int = torch.rand(B, T) + 0.1
    true_valid = torch.ones((B, T), dtype=torch.bool)

    loss_c2, _ = compute_spectral_loss(
        {"logits": logits_base.masked_fill(~slot_valid, -1e9), "slot_mz": slot_mz, "slot_valid": slot_valid, "prec_mz": prec_mz},
        true_mz, true_int, true_valid, match_chunk_size=2,
    )
    loss_c2.backward()
    grad_c2 = logits_base.grad.detach().clone()

    # Compare against unchunked dense reference
    logits_ref = logits_base.detach().clone().requires_grad_(True)
    loss_ref, _ = compute_spectral_loss(
        {"logits": logits_ref.masked_fill(~slot_valid, -1e9), "slot_mz": slot_mz, "slot_valid": slot_valid, "prec_mz": prec_mz},
        true_mz, true_int, true_valid, match_chunk_size=64,
    )
    loss_ref.backward()
    grad_ref = logits_ref.grad.detach().clone()

    assert abs(float(loss_c2.item() - loss_ref.item())) < 1e-6
    assert float((grad_c2 - grad_ref).abs().max().item()) < 1e-6


def test_weights_only_roundtrip_and_model_health_smoke(tmp_path: Path) -> None:
    """Mini end-to-end training smoke must drop loss, roundtrip via `weights_only=True`,
    and PASS 100% of `pipeline/model_health.py` gates (22/22 modules >= 0.01, 0 clamped scalars)."""
    pack_dir = tmp_path / "pack"
    out_dir = tmp_path / "ckpt"
    pack_dir.mkdir(parents=True)

    smis = [
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "COc1ccc2c(c1)oc(=O)cc2O",
        "C[C@H](O)c1ccc(OC)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=C(O)c1ccc(O)cc1",
        "Oc1ccc(/C=C/C(=O)O)cc1",
        "CN1CCC[C@H]1c2cccnc2",
        "COc1cc(/C=C/C(=O)O)ccc1O",
    ]
    mol_rows = []
    graphs = []
    for i, s in enumerate(smis):
        cs = strip_stereo(s)
        g = featurize_molecule(cs, max_frags=64)
        assert cs is not None and g is not None
        graphs.append(g)
        mol_rows.append((i, cs, f"IK{i:012d}", "", g.mol_mass, i >= 6, True, i == 0))
    mols_df = pd.DataFrame(
        mol_rows,
        columns=["mol_idx", "canonical_smiles", "ik14", "murcko", "mol_mass", "is_val", "has_non_e180", "has_e180"],
    )
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), pack_dir / "molecules.parquet")

    # Build 48 synthetic spectra whose peaks match actual cleavage fragment masses so every module gets real signal
    n_spec = 48
    mol_idx = np.array([i % len(smis) for i in range(n_spec)], dtype=np.int32)
    adduct = np.array([1 + (i % 10) for i in range(n_spec)], dtype=np.int8)
    polarity = ADDUCT_POLARITY[adduct].astype(np.int8)
    instrument = np.array([1 + (i % 4) for i in range(n_spec)], dtype=np.int8)
    ce_kind = np.array([i % 3 for i in range(n_spec)], dtype=np.int8)
    ce_known = ce_kind > 0
    ce_min = np.where(ce_kind == 2, 20.0, np.where(ce_kind == 1, 40.0, 0.0)).astype(np.float32)
    ce_ev = np.where(ce_kind > 0, 40.0, 0.0).astype(np.float32)
    ce_max = np.where(ce_kind == 2, 60.0, np.where(ce_kind == 1, 40.0, 0.0)).astype(np.float32)
    is_e180 = np.array([(i % 5 == 0) for i in range(n_spec)], dtype=np.bool_)
    is_val = np.array([mol_idx[i] >= 6 for i in range(n_spec)], dtype=np.bool_)
    prec_mz = np.array([mols_df.loc[m, "mol_mass"] + ADDUCT_PREC_OFFSET[a] for m, a in zip(mol_idx, adduct)], dtype=np.float32)

    m_list, i_list = [], []
    for i in range(n_spec):
        g = graphs[int(mol_idx[i])]
        aid = int(adduct[i])
        pm = float(prec_mz[i])
        c0 = float(ADDUCT_CARRIER_OFFSETS[aid, 0])
        cands = sorted({float(fm + c0) for fm in g.frag_mass if 35.0 <= fm + c0 <= pm - 2.0})
        if len(cands) >= 3:
            pks = np.array([cands[0], cands[len(cands) // 2], cands[-1], pm], dtype=np.float32)
        else:
            pks = np.array([max(45.0, pm - 60.0), max(55.0, pm - 44.0), max(65.0, pm - 18.01), pm], dtype=np.float32)
        pks.sort()
        m_list.append(pks)
        i_list.append(np.array([0.4, 0.8, 1.0, 0.3], dtype=np.float16))
    ptr = np.arange(0, n_spec * 4 + 1, 4, dtype=np.int64)
    np.savez_compressed(
        pack_dir / "spectra.npz",
        peak_ptr=ptr,
        peak_mz=np.concatenate(m_list),
        peak_int=np.concatenate(i_list),
        mol_idx=mol_idx,
        adduct=adduct,
        polarity=polarity,
        instrument=instrument,
        ce_kind=ce_kind,
        ce_min=ce_min,
        ce_ev=ce_ev,
        ce_max=ce_max,
        ce_known=ce_known,
        prec_mz=prec_mz,
        is_e180=is_e180,
        is_val=is_val,
    )

    cfg = _tiny_cfg()
    summary = train(
        pack_dir,
        out_dir,
        cfg=cfg,
        epochs=6,
        batch_size=8,
        lr=3e-3,
        cond_emb_lr_mult=4.0,
        cond_mlp_lr_mult=2.0,
        e180_frac=0.22,
        max_epoch_samples=0,
        n_proc=1,
        device_str="cpu",
        save_every=6,
        use_amp=False,
    )
    assert summary["history"][-1]["train"]["loss"] < summary["history"][0]["train"]["loss"]

    best_pt = out_dir / "fiora_g3_best.pt"
    best_rec_path = out_dir / "fiora_g3_best.record.json"
    assert best_pt.is_file() and best_rec_path.is_file()
    rec = json.loads(best_rec_path.read_text())
    failures = model_health.check_record(rec)
    assert not failures, f"model_health.py failed on smoke training: {failures}"
    assert set(rec["rel_l2"].keys()) == set(TRACKED_MODULES)

    # weights_only=True roundtrip bit-exact parity
    m1, _ = load_checkpoint(best_pt, device="cpu", use_ema=True)
    rt_pt = tmp_path / "roundtrip.pt"
    save_checkpoint(rt_pt, m1, meta={"test": True})
    m2, meta2 = load_checkpoint(rt_pt, device="cpu", use_ema=False)
    assert meta2 == {"test": True}
    b = collate_graphs([graphs[0]], adducts=[1], instruments=[1], ce_kinds=[2], ce_mins=[20.0], ce_evs=[40.0], ce_maxs=[60.0], ce_knowns=[True])
    with torch.no_grad():
        assert torch.equal(m1(b)["logits"], m2(b)["logits"])


def test_e180_hard_cap_and_forward_slot_replace_and_three_way_stdR() -> None:
    """Verify strict `e180 <= 0.25` enforcement, OFF parity, AND exact `stdR == 1.0` (`0%` prior
    shrinkage) for BOTH replacing `FIORA v2` AND 3-way `GLACIER v2 + FIORA v2 + FIORA-G3`."""
    from pipeline.results.w29a_fiora_g3_graphormer.eval_w29a_stage1 import blend_three_forward_into_glacier_slot

    rng = np.random.default_rng(7)
    with pytest.raises(ValueError):
        _sample_epoch_indices(np.arange(100), np.arange(100, 200), e180_frac=0.30, rng=rng)

    idx = _sample_epoch_indices(np.arange(1000), np.arange(1000, 2000), e180_frac=0.22, rng=rng)
    assert (idx >= 1000).mean() <= 0.25

    s_mol = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)
    g2 = np.concatenate([rng.normal(0.5, 0.15, 10), rng.normal(0.3, 0.2, 10), np.full(10, np.nan)])
    fi = rng.normal(0.4, 0.1, 30)
    fg3 = rng.normal(0.42, 0.12, 30)

    # OFF parity
    off_out, _ = blend_three_forward_into_glacier_slot(g2, fi, fg3, s_mol, 3, w_fiora=0.0, w_fg3=0.0)
    np.testing.assert_array_equal(off_out, g2)

    # Mode A: Replace FIORA v2 (`w_fiora=0.0, w_fg3=0.14`)
    rep_out, st_rep = blend_three_forward_into_glacier_slot(g2, None, fg3, s_mol, 3, w_fiora=0.0, w_fg3=0.14, fill_na_k=True)
    assert st_rep["n_blended"] == 2 and st_rep["n_backfilled"] == 1
    assert st_rep["max_std_err"] < 1e-12 and st_rep["max_mean_err"] < 1e-12
    assert np.isfinite(rep_out[20:]).all()

    # Mode B: 3-Way (`w_fiora=0.14, w_fg3=0.14`)
    tw_out, st_tw = blend_three_forward_into_glacier_slot(g2, fi, fg3, s_mol, 3, w_fiora=0.14, w_fg3=0.14, fill_na_k=True)
    assert st_tw["n_blended"] == 2 and st_tw["n_backfilled"] == 1
    assert st_tw["max_std_err"] < 1e-12 and st_tw["max_mean_err"] < 1e-12
    assert np.isfinite(tw_out[20:]).all()


def test_eval_gpu_run_score_with_metasci_p3_and_parity(tmp_path: Path) -> None:
    """End-to-end test of `eval_gpu.run_score` WITH `--metasci-dir`, `S_sel P1`, `P3`, and parity JSON."""
    from pipeline.fiora_g3.eval_gpu import run_score

    torch.manual_seed(42)
    cfg = _tiny_cfg()
    model = FioraG3Model(cfg).eval()
    ckpt_path = tmp_path / "tiny.pt"
    save_checkpoint(ckpt_path, model, ema_state=model.state_dict(), meta={"epoch": 1, "global_step": 10})

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    mols_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products",
            "molecule_id": "m1",
            "polarity": "pos_only",
            "has_na_k": False,
            "adducts_csv": "[M+H]+",
        },
        {
            "dataset": "timsbench_plant_standards",
            "molecule_id": "m2",
            "polarity": "neg_only",
            "has_na_k": False,
            "adducts_csv": "[M-H]-",
        },
    ])
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), bundle / "molecules.parquet")

    cand_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0,
            "smiles": "C[C@H](O)c1ccc(OC)cc1", "formula_key": "C9H12O2", "in_shortlist": True,
            "is_answer": True, "prior": 0.5, "glacier_v2_bf": 0.6, "fiora_u16_hybrid": 0.55, "fiora_u16_entropy": 0.50,
        },
        {
            "dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K2", "orig_row": 1,
            "smiles": "C[C@@H](O)c1ccc(OC)cc1", "formula_key": "C9H12O2", "in_shortlist": True,
            "is_answer": False, "prior": 0.4, "glacier_v2_bf": 0.5, "fiora_u16_hybrid": 0.45, "fiora_u16_entropy": 0.42,
        },
        {
            "dataset": "timsbench_plant_standards", "molecule_id": "m2", "key": "K3", "orig_row": 0,
            "smiles": "O=C(O)c1ccc(O)cc1", "formula_key": "C7H6O3", "in_shortlist": True,
            "is_answer": True, "prior": 0.6, "glacier_v2_bf": 0.7, "fiora_u16_hybrid": 0.65, "fiora_u16_entropy": 0.60,
        },
        {
            "dataset": "timsbench_plant_standards", "molecule_id": "m2", "key": "K4", "orig_row": 1,
            "smiles": "COc1ccc2c(c1)oc(=O)cc2O", "formula_key": "C10H8O4", "in_shortlist": True,
            "is_answer": False, "prior": 0.3, "glacier_v2_bf": 0.4, "fiora_u16_hybrid": 0.35, "fiora_u16_entropy": 0.30,
        },
    ])
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), bundle / "candidates.parquet")

    q_df = pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "m1", "spectrum_id": "s1",
            "ms2_mzs": [121.0289, 137.0597, 151.0390], "ms2_normalized_intensities": [0.4, 1.0, 0.7],
            "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF",
            "precursor_mz": 167.0703, "collision_energy_ev": "20,40,60",
        },
        {
            "dataset": "timsbench_plant_standards", "molecule_id": "m2", "spectrum_id": "s2",
            "ms2_mzs": [93.0346, 119.0139], "ms2_normalized_intensities": [1.0, 0.6],
            "adduct": "[M-H]-", "ionization_mode": "negative", "instrument_type": "timsTOF",
            "precursor_mz": 137.0244, "collision_energy_ev": "40",
        },
    ])
    pq.write_table(pa.Table.from_pandas(q_df, preserve_index=False), bundle / "queries_up_to_3_spectra.parquet")
    pq.write_table(pa.Table.from_pandas(q_df, preserve_index=False), bundle / "queries_up_to_16_spectra.parquet")

    donors_df = pd.DataFrame([{"dataset": "enveda_natural_products", "molecule_id": "m1", "donor_molecule_id": "m1"}])
    pq.write_table(pa.Table.from_pandas(donors_df, preserve_index=False), bundle / "s_sel_p1_donors.parquet")
    pq.write_table(
        pa.Table.from_pandas(cand_df.iloc[:2][["dataset", "molecule_id", "key", "orig_row"]], preserve_index=False),
        bundle / "s_sel_rows.parquet",
    )

    # Synthetic MetaSci zero-shot holdout pack
    ms_dir = tmp_path / "metasci"
    ms_dir.mkdir()
    g_ms = featurize_molecule("O=C(O)c1ccc(O)cc1", max_frags=64)
    assert g_ms is not None
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([{"mol_idx": 0, "canonical_smiles": g_ms.canonical_smiles, "ik14": "MS000000000000", "mol_mass": g_ms.mol_mass}]),
            preserve_index=False,
        ),
        ms_dir / "metasci_zs_molecules.parquet",
    )
    np.savez_compressed(
        ms_dir / "metasci_zs.npz",
        peak_ptr=np.array([0, 2], dtype=np.int64),
        peak_mz=np.array([93.0346, 119.0139], dtype=np.float32),
        peak_int=np.array([1.0, 0.6], dtype=np.float16),
        mol_idx=np.array([0], dtype=np.int32),
        adduct=np.array([2], dtype=np.int8),
        instrument=np.array([1], dtype=np.int8),
        ce_kind=np.array([1], dtype=np.int8),
        ce_min=np.array([40.0], dtype=np.float32),
        ce_ev=np.array([40.0], dtype=np.float32),
        ce_max=np.array([40.0], dtype=np.float32),
        ce_known=np.array([True], dtype=np.bool_),
        prec_mz=np.array([137.0244], dtype=np.float32),
    )

    eval_out = tmp_path / "eval_out"
    rep = run_score(
        ckpt_path, bundle, eval_out,
        mode="full", device="cpu", batch_size=8, n_proc=1, metasci_dir=ms_dir, run_parity=True,
    )
    assert (eval_out / "dev04_scores_full.parquet").is_file()
    assert (eval_out / "s_sel_p1_null_scores.parquet").is_file()
    assert (eval_out / "eval_full_report.json").is_file()
    assert rep["p3_blind_max_abs"] == 0.0 and rep["p3_blind_pass"] is True
    assert rep["p3_stereo_max_abs_diff"] == 0.0 and rep["p3_stereo_pass"] is True
    assert rep["p3_pass"] is True
    assert rep["parity_pass"] is True and isinstance(rep["gpu_cpu_parity"], dict)
    assert isinstance(rep["metasci_zs"], dict) and rep["metasci_zs"]["n"] == 1
    assert "enveda_natural_products" in rep["diagnostics_u16_native"]["by_dataset"]
    assert "vs_fiora_v2" in rep["diagnostics_u16_native"]["by_dataset"]["enveda_natural_products"]
    assert rep["errors"] == {}
    # Verify full mode wrote both u16 and u3 columns incrementally
    full_df = pq.read_table(eval_out / "dev04_scores_full.parquet").to_pandas()
    assert {"fg3_u16_hybrid", "fg3_u16_entropy", "fg3_u3_hybrid"}.issubset(set(full_df.columns))

    # Also verify trimmed phase0 mode (Enveda + TIMS u16 ONLY, skips u3 & S_sel P1)
    p0_out = tmp_path / "eval_p0"
    p0_rep = run_score(
        ckpt_path, bundle, p0_out,
        mode="phase0", device="cpu", batch_size=8, n_proc=1, metasci_dir=ms_dir, run_parity=False,
    )
    assert (p0_out / "dev04_scores_phase0.parquet").is_file()
    assert (p0_out / "eval_phase0_report.json").is_file()
    assert p0_rep["diagnostics_u3_native"] is None
    assert p0_rep["s_sel_p1_status"] == "not_run"
    assert p0_rep["p3_pass"] is True

    # Verify Blocker 4 fault isolation: exception in parity must NOT lose parquet or JSON report
    from pipeline.fiora_g3 import eval_gpu as EG

    orig_par = EG.run_gpu_cpu_parity_check
    try:
        def _boom(*a, **k):
            raise RuntimeError("injected_parity_error")
        EG.run_gpu_cpu_parity_check = _boom
        fault_out = tmp_path / "eval_fault"
        f_rep = run_score(
            ckpt_path, bundle, fault_out,
            mode="phase0", device="cpu", batch_size=8, n_proc=1, metasci_dir=None, run_parity=True,
        )
        assert (fault_out / "dev04_scores_phase0.parquet").is_file()
        assert (fault_out / "eval_phase0_report.json").is_file()
        assert f_rep["parity_pass"] is False and "injected_parity_error" in f_rep["errors"].get("parity", "")
    finally:
        EG.run_gpu_cpu_parity_check = orig_par


def test_phase0_strict_gate_and_honest_timeout_cu_ceilings() -> None:
    """Verify Blocker 2 & 3: strict Phase-0 gate (enveda_u16_hybrid >= 0.36 AND p0_health_rc == 0
    AND p3_pass == True) and exact timeout-derived worst-case CU ceilings."""
    from pipeline.fiora_g3.colab_run import (
        A100_APPROVED_MAX_CU,
        A100_CU_PER_HR_CLIENT,
        A100_TIMEOUTS,
        L4_APPROVED_MAX_CU,
        L4_CU_PER_HR_CLIENT,
        L4_TIMEOUTS,
        _check_phase0_gate,
        compute_worst_case_cu,
    )
    from pipeline.fiora_g3.eval_gpu import PHASE0_DATASETS

    assert PHASE0_DATASETS == ("enveda_natural_products", "timsbench_plant_standards")

    a100_wc = compute_worst_case_cu(A100_TIMEOUTS, A100_CU_PER_HR_CLIENT)
    l4_wc = compute_worst_case_cu(L4_TIMEOUTS, L4_CU_PER_HR_CLIENT)
    assert A100_CU_PER_HR_CLIENT == pytest.approx(12.0)
    assert a100_wc["worst_case_cu"] == pytest.approx(45.4, abs=0.05)
    assert a100_wc["worst_case_cu"] <= A100_APPROVED_MAX_CU == 46.0
    assert l4_wc["worst_case_cu"] == pytest.approx(18.06, abs=0.05)
    assert l4_wc["worst_case_cu"] <= L4_APPROVED_MAX_CU == 20.0

    def _mk_rep(hyb: float, ent: float, p3_pass: bool = True, blind: float = 0.0, stereo: float = 0.0) -> dict:
        return {
            "p3_pass": p3_pass,
            "p3_blind_max_abs": blind,
            "p3_stereo_max_abs_diff": stereo,
            "diagnostics_u16_native": {
                "by_dataset": {
                    "enveda_natural_products": {
                        "fg3_hybrid": {"mrr25": hyb},
                        "fg3_entropy": {"mrr25": ent},
                    },
                    "timsbench_plant_standards": {
                        "fg3_hybrid": {"mrr25": 0.45},
                    },
                }
            },
        }

    # Must FAIL if hybrid < 0.36 EVEN WHEN entropy >= 0.36!
    go_low_hyb, s1 = _check_phase0_gate(_mk_rep(0.359, 0.42), p0_health_rc=0, min_enveda_mrr=0.36)
    assert go_low_hyb is False and s1["enveda_hyb_pass"] is False

    # Must FAIL if p0_health_rc != 0!
    go_bad_mh, s2 = _check_phase0_gate(_mk_rep(0.42, 0.42), p0_health_rc=1, min_enveda_mrr=0.36)
    assert go_bad_mh is False and s2["p0_health_pass"] is False

    # Must FAIL if p3_pass is False!
    go_bad_p3, s3 = _check_phase0_gate(_mk_rep(0.42, 0.42, p3_pass=False, blind=1e-4), p0_health_rc=0, min_enveda_mrr=0.36)
    assert go_bad_p3 is False and s3["p3_pass"] is False

    # PASSES only when ALL 3 pass!
    go_ok, s4 = _check_phase0_gate(_mk_rep(0.36, 0.35), p0_health_rc=0, min_enveda_mrr=0.36)
    assert go_ok is True and s4["enveda_hyb_pass"] is True and s4["p0_health_pass"] is True and s4["p3_pass"] is True


def test_pack_verification_rejects_leakage(tmp_path: Path) -> None:
    """`verify_stage1_pack` must strictly reject CASMI reads or any non-zero overlap."""
    from pipeline.fiora_g3.colab_run import verify_stage1_pack

    pdir = tmp_path / "bad_pack"
    pdir.mkdir()
    (pdir / "manifest.json").write_text(json.dumps({
        "casmi_files_read": 1,
        "anti_leakage": {"final_ik14_overlap_with_enveda_all": 0},
        "timstof_conditioning_rule": {"remaining_non_e180_null_ce_timstof": 0},
        "files": {},
    }))
    with pytest.raises(ValueError, match="casmi_files_read"):
        verify_stage1_pack(pdir, verify_sha256=False)

    (pdir / "manifest.json").write_text(json.dumps({
        "casmi_files_read": 0,
        "anti_leakage": {"final_ik14_overlap_with_enveda_all": 2},
        "timstof_conditioning_rule": {"remaining_non_e180_null_ce_timstof": 0},
        "files": {},
    }))
    with pytest.raises(ValueError, match="non-zero leakage"):
        verify_stage1_pack(pdir, verify_sha256=False)


def test_sim_cache_bit_exact_and_merge204060_ensemble_bundle(tmp_path: Path) -> None:
    """Verify `sim_cache` bit-exactness, `fiora_g3_ensemble_v1` `weights_only=True` roundtrip,
    `merge204060` null-CE scoring, exact 50/50 raw_mean averaging, and single-call P3 == 0.0."""
    from pipeline.fiora_g3.infer import (
        ENSEMBLE_FORMAT,
        build_fiora_g3_ensemble_bundle,
        load_fiora_g3_bundle,
        run_single_call_p3_check,
        score_fiora_g3_bundle_queries,
    )
    from pipeline.fiora_g3.model import save_checkpoint
    from pipeline.fiora_g3.scoring import score_candidate_queries

    cfg = _tiny_cfg()
    torch.manual_seed(101)
    m1 = FioraG3Model(cfg).eval()
    torch.manual_seed(202)
    m2 = FioraG3Model(cfg).eval()
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    save_checkpoint(p1, m1, ema_state=m1.state_dict(), meta={"epoch": 16, "global_step": 100})
    save_checkpoint(p2, m2, ema_state=m2.state_dict(), meta={"epoch": 3, "global_step": 200})

    ens_path = tmp_path / "ens50.pt"
    man = build_fiora_g3_ensemble_bundle(
        [p1, p2], ens_path, member_names=["s15", "s2"], weights=[0.5, 0.5], combine="raw_mean", manifest_out=tmp_path / "man.json"
    )
    assert man["format"] == ENSEMBLE_FORMAT and man["weights_only_roundtrip_exact"] is True

    smis = [
        "C[C@H](O)c1ccc(O)cc1",
        "C[C@@H](O)c1ccc(O)cc1",
        "COc1ccc2c(c1)oc(=O)c1ccccc21",
        "Cc1ccc(O)cc1",
    ]
    mids = ["q1", "q1", "q1", "q2"]
    qmap = {
        "q1": [{
            "mz": np.array([121.029, 137.060, 151.039], dtype=np.float64),
            "inten": np.array([0.8, 1.0, 0.5], dtype=np.float64),
            "precursor_mz": 227.070,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_class": "timsTOF",
            "instrument_type": "timsTOF",
            "ce_ev": None,  # exercises merge204060!
        }],
        "q2": [{
            "mz": np.array([91.054, 107.049], dtype=np.float64),
            "inten": np.array([0.6, 1.0], dtype=np.float64),
            "precursor_mz": 109.065,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_class": "Orbitrap",
            "instrument_type": "Orbitrap",
            "ce_ev": [35.0],
        }],
    }

    # 1. sim_cache must match uncached scoring within <= 1e-9 batch-padding parity
    sc_uncached = score_candidate_queries(m1, smis, mids, qmap, device="cpu", batch_size=2, n_proc=1, null_ce_policy="merge204060", use_amp=False)
    cache: dict = {}
    sc_pass1 = score_candidate_queries(m1, smis, mids, qmap, device="cpu", batch_size=2, n_proc=1, null_ce_policy="merge204060", sim_cache=cache, use_amp=False)
    assert len(cache) > 0
    sc_pass2 = score_candidate_queries(m1, smis, mids, qmap, device="cpu", batch_size=2, n_proc=1, null_ce_policy="merge204060", sim_cache=cache, use_amp=False)
    for k in ("hybrid", "cosine", "entropy"):
        assert np.max(np.abs(sc_uncached[k] - sc_pass1[k])) <= 1e-9
        assert np.max(np.abs(sc_uncached[k] - sc_pass2[k])) <= 1e-9

    # 2. Ensemble 50/50 raw_mean equals exact 0.5 * m1 + 0.5 * m2
    sc_m2 = score_candidate_queries(m2, smis, mids, qmap, device="cpu", batch_size=2, n_proc=1, null_ce_policy="merge204060", use_amp=False)
    h_ens = load_fiora_g3_bundle(ens_path, device="cpu")
    assert h_ens.is_ensemble is True and len(h_ens.models) == 2
    sc_ens = score_fiora_g3_bundle_queries(h_ens, smis, mids, qmap, device="cpu", batch_size=2, n_proc=1, null_ce_policy="merge204060", use_amp=False)
    for k in ("hybrid", "cosine", "entropy"):
        assert np.max(np.abs(sc_ens[k] - 0.5 * (sc_uncached[k] + sc_m2[k]))) < 1e-12

    # 3. Single-call unstripped P3 check on 50/50 ensemble
    p3 = run_single_call_p3_check(h_ens, smis, mids, qmap, device="cpu", batch_size=2, null_ce_policy="merge204060", use_amp=False)
    assert p3["p3_pass"] is True
    assert p3["p3_blind_max_abs"] == 0.0
    assert p3["p3_stereo_max_abs_diff"] == 0.0 and p3["p3_stereo_n_checked"] == 2


def test_score_mass_vnp_u3b2_and_stage2_timsbench_eval(tmp_path: Path) -> None:
    """Verify `score_mass_vnp_u3b2` (with dev23 DB slice extraction) and `score_stage2_timsbench_ens50`."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.fiora_g3.infer import score_mass_vnp_u3b2, score_stage2_timsbench_ens50
    from pipeline.fiora_g3.model import save_checkpoint

    cfg = _tiny_cfg()
    torch.manual_seed(33)
    m1 = FioraG3Model(cfg).eval()
    torch.manual_seed(44)
    m2 = FioraG3Model(cfg).eval()
    p1 = tmp_path / "s15.pt"
    p2 = tmp_path / "s2.pt"
    save_checkpoint(p1, m1, ema_state=m1.state_dict(), meta={"epoch": 8, "global_step": 80})
    save_checkpoint(p2, m2, ema_state=m2.state_dict(), meta={"epoch": 3, "global_step": 30})

    # Synthetic w30a pairs + scans + exact-query-aligned DB candidates
    pairs_pq = tmp_path / "full_union_top25_pairs.parquet"
    scans_pq = tmp_path / "up16_scans_dev23.parquet"
    db_cand_pq = tmp_path / "candidates.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["enveda_natural_products", "enveda_natural_products", "gnps_timstof_stress"],
            "molecule_id": ["m1", "m1", "m2"],
            "smiles": ["C[C@H](O)c1ccccc1", "Cc1ccc(O)cc1", "COc1ccccc1"],
            "comp_key": ["K1", "K2", "K3"],
            "formula_key": [1, 1, 2],
            "in_b2_base": [True, True, False],
            "in_b2_3a": [False, False, False],
            "in_b2_3b": [False, False, False],
        }), preserve_index=False),
        pairs_pq,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["enveda_natural_products"],
            "molecule_id": ["m1"],
            "ms2_mzs": [[77.039, 105.034]],
            "ms2_normalized_intensities": [[0.5, 1.0]],
            "precursor_mz": [123.081],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "instrument_type": ["timsTOF"],
            "collision_energy_ev": [None],
        }), preserve_index=False),
        scans_pq,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["enveda_natural_products", "public_natural_products"],
            "molecule_id": ["m1", "m99"],
            "key": ["K1", "K99"],
            "orig_row": [0, 0],
            "smiles": ["C[C@H](O)c1ccccc1", "COc1ccccc1"],
        }), preserve_index=False),
        db_cand_pq,
    )
    rep_vnp = score_mass_vnp_u3b2(
        p1, pairs_pq, scans_pq, tmp_path / "vnp_out",
        db_candidates_parquet=db_cand_pq, device="cpu", batch_size=2, n_proc=1, use_amp=False,
    )
    assert rep_vnp["n_virtual_pairs"] == 2  # filtered to b2_union!
    assert rep_vnp["db_shortlist_dev23_exact_query_aligned"] is True
    assert rep_vnp["db_shortlist_dev23_rows_scored"] == 1
    assert rep_vnp["p3"]["p3_pass"] is True

    # Synthetic TIMS Bench bundle (verify Stage-2 eval scores ONLY timsbench_plant_standards!)
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["timsbench_plant_standards", "enveda_natural_products"],
            "molecule_id": ["t1", "e1"],
            "polarity": ["pos_only", "pos_only"],
            "has_na_k": [False, False],
            "adducts_csv": ["[M+H]+", "[M+H]+"],
        }), preserve_index=False),
        bdir / "molecules.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["timsbench_plant_standards", "timsbench_plant_standards", "enveda_natural_products"],
            "molecule_id": ["t1", "t1", "e1"],
            "key": ["KT1", "KT2", "KE1"],
            "orig_row": [0, 1, 0],
            "smiles": ["C[C@H](O)c1ccccc1", "Cc1ccc(O)cc1", "COc1ccccc1"],
            "is_answer": [True, False, True],
            "glacier_v2_bf": [0.6, 0.3, 0.7],
        }), preserve_index=False),
        bdir / "candidates.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({
            "dataset": ["timsbench_plant_standards", "enveda_natural_products"],
            "molecule_id": ["t1", "e1"],
            "ms2_mzs": [[77.039, 105.034], [91.054]],
            "ms2_normalized_intensities": [[0.5, 1.0], [1.0]],
            "precursor_mz": [123.081, 109.065],
            "adduct": [None, "[M+H]+"],
            "ionization_mode": [None, "positive"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "collision_energy_ev": [None, [35.0]],
        }), preserve_index=False),
        bdir / "queries_up_to_16_spectra.parquet",
    )
    rep_s2 = score_stage2_timsbench_ens50(
        p1, p2, bdir, tmp_path / "s2_eval", device="cpu", batch_size=2, n_proc=1, use_amp=False, run_parity=True
    )
    assert rep_s2["evaluated_dataset_strictly_zero_shot"] == "timsbench_plant_standards"
    assert rep_s2["n_molecules"] == 1 and rep_s2["n_candidate_rows"] == 2
    assert list(rep_s2["diagnostics_ens50"]["by_dataset"].keys()) == ["timsbench_plant_standards"]
    assert rep_s2["p3"]["p3_pass"] is True
    assert rep_s2["ensemble_bundle"]["weights_only_roundtrip_exact"] is True
    assert "two_sided_spread_ratio" in rep_s2
    assert "spread_ratio_le_1_25_pass" in rep_s2


def test_stage15_stage2_weighting_mixing_and_gate(tmp_path: Path) -> None:
    """Verify Na/K 2.5x + >500Da 1.5x sample weights, Stage-2 70/30 mixing, pinned SHA-256 rejection, and S1.5->S2 gate."""
    from pipeline.fiora_g3.chemistry import ADDUCT_TO_ID, INSTRUMENT_TO_ID
    from pipeline.fiora_g3.colab_run_s15_s2 import (
        A100_CU_PER_HR_CLIENT,
        A100_S15_S2_APPROVED_MAX_CU,
        A100_S15_S2_TIMEOUTS,
        EXPECTED_DEV04_BUNDLE_SHA256S,
        EXPECTED_STAGE1_PACK_SHA256S,
        EXPECTED_STAGE2_PACK_SHA256S,
        EXPECTED_W30A_PACK_SHA256S,
        L4_CU_PER_HR_CLIENT,
        L4_S15_S2_APPROVED_MAX_CU,
        L4_S15_S2_TIMEOUTS,
        check_stage15_to_stage2_gate,
        compute_s15_s2_worst_case_cu,
        verify_pinned_sha256s,
    )
    from pipeline.fiora_g3.train_stage15_stage2 import compute_sample_weights, sample_stage2_epoch_indices

    # 0. Pinned SHA-256 verification must cover all 4 directory maps and fail closed on tamper!
    assert len(EXPECTED_STAGE1_PACK_SHA256S) == 4
    assert len(EXPECTED_STAGE2_PACK_SHA256S) == 2
    assert len(EXPECTED_DEV04_BUNDLE_SHA256S) == 6
    assert len(EXPECTED_W30A_PACK_SHA256S) == 2
    tdir = tmp_path / "tamper"
    tdir.mkdir()
    (tdir / "foo.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Pinned SHA-256 mismatch"):
        verify_pinned_sha256s(tdir, {"foo.bin": "0" * 64}, "test_input")

    # 1. Sample weights
    sp = {
        "is_e180": np.array([False, False, False, False, True], dtype=bool),
        "instrument": np.array([INSTRUMENT_TO_ID["Orbitrap"], INSTRUMENT_TO_ID["Orbitrap"], INSTRUMENT_TO_ID["Orbitrap"], INSTRUMENT_TO_ID["Orbitrap"], INSTRUMENT_TO_ID["timsTOF"]], dtype=np.int8),
        "adduct": np.array([ADDUCT_TO_ID["[M+H]+"], ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"], ADDUCT_TO_ID["[M+H]+"], ADDUCT_TO_ID["[M+Na]+"]], dtype=np.int8),
        "mol_idx": np.array([0, 1, 2, 3, 4], dtype=np.int32),
    }
    mol_mass = np.array([250.0, 350.0, 400.0, 620.0, 320.0], dtype=np.float32)
    w = compute_sample_weights(sp, mol_mass, np.ones(5, dtype=bool), nak_weight=2.5, heavy_weight=1.5)
    assert float(w[1]) == pytest.approx(2.5)   # [M+Na]+ non-e180
    assert float(w[2]) == pytest.approx(2.5)   # [M+K]+ non-e180
    assert float(w[3]) == pytest.approx(1.5)   # >500 Da non-e180
    assert float(w[4]) == pytest.approx(1.5)   # [M+Na]+ e180 mild boost

    # 2. Stage-2 70% replay / 30% real timsTOF+NP mixer
    rng = np.random.default_rng(7)
    idx, cnts = sample_stage2_epoch_indices(
        enveda_idx=np.arange(0, 813),
        metasci_idx=np.arange(813, 1440),
        timstof_np_idx=np.arange(1440, 15797),
        pub_np_idx=np.arange(15797, 101245),
        replay_non_e180_idx=np.arange(101245, 500000),
        replay_e180_idx=np.arange(500000, 1300000),
        total_samples=256000,
        rng=rng,
        e180_frac=0.22,
        stage2_frac=0.30,
    )
    assert len(idx) == 256000
    assert cnts["stage2_total"] / cnts["epoch_total"] == pytest.approx(0.30, abs=0.005)
    assert cnts["replay_e180"] / cnts["epoch_total"] == pytest.approx(0.22, abs=0.005)
    assert cnts["enveda_np"] == 813 * 4 and cnts["metasci_timstof"] == 627 * 3

    # 3. Honest timeout-derived CU ceilings aligned with colab_client.APPROX_CU_PER_HR
    a100_wc = compute_s15_s2_worst_case_cu(A100_S15_S2_TIMEOUTS, A100_CU_PER_HR_CLIENT)
    l4_wc = compute_s15_s2_worst_case_cu(L4_S15_S2_TIMEOUTS, L4_CU_PER_HR_CLIENT)
    assert a100_wc["worst_case_cu"] <= A100_S15_S2_APPROVED_MAX_CU
    assert l4_wc["worst_case_cu"] <= L4_S15_S2_APPROVED_MAX_CU

    # 4. Strict Stage-1.5 -> Stage-2 gate
    def _tsum(val_hyb: float) -> dict:
        return {"history": [{"epoch": 1, "val_non_e180": {"loss": 1.0 - val_hyb, "hybrid_frag": val_hyb}}]}

    def _erep(env_ent: float, p3: bool = True) -> dict:
        return {
            "p3_pass": p3,
            "p3_blind_max_abs": 0.0 if p3 else 1e-3,
            "p3_stereo_max_abs_diff": 0.0,
            "diagnostics_u16_native": {"by_dataset": {"enveda_natural_products": {"fg3_entropy": {"mrr25": env_ent}, "fg3_hybrid": {"mrr25": env_ent - 0.01}}}},
        }

    # Fail when neither val_non_e180 >= 0.648 nor enveda_ent >= 0.515
    assert check_stage15_to_stage2_gate(_tsum(0.647), _erep(0.514), s15_health_rc=0)[0] is False
    # Fail when health_rc != 0
    assert check_stage15_to_stage2_gate(_tsum(0.655), _erep(0.525), s15_health_rc=1)[0] is False
    # Fail when P3 fails
    assert check_stage15_to_stage2_gate(_tsum(0.655), _erep(0.525, p3=False), s15_health_rc=0)[0] is False
    # Pass when val_non_e180 >= 0.648 OR enveda_ent >= 0.515 (and health + P3 pass)
    assert check_stage15_to_stage2_gate(_tsum(0.649), _erep(0.510), s15_health_rc=0)[0] is True
    assert check_stage15_to_stage2_gate(_tsum(0.645), _erep(0.516), s15_health_rc=0)[0] is True


def test_mass_vnp_exact_query_alignment_and_reuse(tmp_path: Path):
    """Verify `score_mass_vnp_u3b2` reuses exact-match dev04 DB scores AND live-rescores differing queries."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.fiora_g3.infer import score_mass_vnp_u3b2
    from pipeline.fiora_g3.model import save_checkpoint

    cfg = _tiny_cfg()
    model = FioraG3Model(cfg).eval()
    ckpt = tmp_path / "tiny_s15.pt"
    save_checkpoint(ckpt, model, ema_state=model.state_dict(), meta={"epoch": 8, "global_step": 80})

    # Two queries: m1 identical between dev04 and dev23; m2 has different adduct in dev23 (TIMS Bench case)
    scans_dev23 = pd.DataFrame([
        {
            "dataset": "enveda_natural_products", "molecule_id": "m1", "adduct": "[M+H]+",
            "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 181.0706,
            "collision_energy_ev": 20.0, "ms2_mzs": [105.0335, 163.0601], "ms2_normalized_intensities": [0.7, 0.3],
        },
        {
            "dataset": "timsbench_plant_standards", "molecule_id": "m2", "adduct": "[M+H]+",
            "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 195.0877,
            "collision_energy_ev": None, "ms2_mzs": [138.0662, 195.0877], "ms2_normalized_intensities": [0.6, 0.4],
        },
    ])
    scans_dev04 = scans_dev23.copy()
    scans_dev04.loc[1, "adduct"] = "nan"  # differs from dev23!

    pairs_df = pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "in_b2_base": True, "in_b2_3a": False, "in_b2_3b": False},
        {"dataset": "timsbench_plant_standards", "molecule_id": "m2", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "in_b2_base": False, "in_b2_3a": True, "in_b2_3b": False},
    ])
    cand_df = pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0, "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"dataset": "timsbench_plant_standards", "molecule_id": "m2", "key": "K2", "orig_row": 1, "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
    ])
    dev04_scores = pd.DataFrame([
        {"dataset": "enveda_natural_products", "molecule_id": "m1", "key": "K1", "orig_row": 0, "fg3_u16_hybrid": 0.4242, "fg3_u16_entropy": 0.5151, "fg3_u16_cosine": 0.3333, "fg3_u16_n_spec": 1},
        {"dataset": "timsbench_plant_standards", "molecule_id": "m2", "key": "K2", "orig_row": 1, "fg3_u16_hybrid": 0.0, "fg3_u16_entropy": 0.0, "fg3_u16_cosine": 0.0, "fg3_u16_n_spec": 0},
    ])

    p_pairs = tmp_path / "pairs.parquet"
    p_s23 = tmp_path / "scans23.parquet"
    p_s04 = tmp_path / "scans04.parquet"
    p_cand = tmp_path / "cand.parquet"
    p_d04 = tmp_path / "dev04_scores.parquet"
    for df, p in ((pairs_df, p_pairs), (scans_dev23, p_s23), (scans_dev04, p_s04), (cand_df, p_cand), (dev04_scores, p_d04)):
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p)

    out_dir = tmp_path / "out_vnp"
    rep = score_mass_vnp_u3b2(
        ckpt, p_pairs, p_s23, out_dir,
        db_candidates_parquet=p_cand,
        dev04_scores_parquet=p_d04,
        dev04_queries_parquet=p_s04,
        device="cpu", batch_size=4, n_proc=1,
        null_ce_policy="merge204060", use_amp=False,
    )
    assert rep["n_virtual_pairs"] == 2
    assert rep["db_shortlist_dev23_exact_query_aligned"] is True
    assert rep["db_shortlist_dev23_rows_scored"] == 2
    assert rep["db_shortlist_dev23_rows_reused_exact_match"] == 1
    assert rep["db_shortlist_dev23_rows_rescored_live"] == 1
    assert rep["db_shortlist_dev23_differing_queries"] == 1
    assert rep["p3"]["p3_pass"] is True

    db_out = pq.read_table(out_dir / "dev23_db_shortlist_fg3_s15.parquet").to_pandas()
    m1_row = db_out[db_out["molecule_id"] == "m1"].iloc[0]
    m2_row = db_out[db_out["molecule_id"] == "m2"].iloc[0]
    assert float(m1_row["fg3_s15_hybrid"]) == pytest.approx(0.4242, abs=1e-6)  # exact reuse!
    assert int(m2_row["fg3_s15_n_spec"]) == 1  # live rescored with real [M+H]+ adduct!


def test_prod_scorer_non_nak_routing_and_variance_lock() -> None:
    """Verify blind `non_nak` query routing, exact `stdR == 1.0`, `0%` prior shrinkage, and Na/K + OFF invariance."""
    from pipeline.fiora_g3.prod_scorer import (
        blend_fiora_g3_into_combiner_v2,
        compute_non_nak_mol_mask,
    )

    mols = ["m_mh", "m_neg", "m_na", "m_k_alias", "m_mixed_na", "m_empty"]
    qmap = {
        "m_mh": [{"adduct": "[M+H]+"}],
        "m_neg": [{"adduct": "[M+CH2O2-H]-"}, {"adduct": "[M-H]-"}],
        "m_na": [{"adduct": "[M+Na]+"}],
        "m_k_alias": [{"adduct": "M+K"}],
        "m_mixed_na": [{"adduct": "[M+H]+"}, {"adduct": "[M+Na]+"}],
        "m_empty": [],
    }
    mask = compute_non_nak_mol_mask(mols, qmap)
    assert mask.tolist() == [True, True, False, False, False, False]

    rng = np.random.default_rng(20261213)
    sl_mol = np.repeat(np.arange(len(mols), dtype=np.int64), 10)
    cv2 = rng.normal(loc=2.5, scale=1.7, size=len(sl_mol))
    fg3 = rng.normal(loc=0.45, scale=0.12, size=len(sl_mol))

    # 1. Bit-exact OFF invariance at weight=0.0
    out_off, st_off = blend_fiora_g3_into_combiner_v2(cv2, fg3, sl_mol, len(mols), weight=0.0, non_nak_mol_mask=mask)
    assert np.array_equal(out_off, cv2)
    assert st_off["n_blended"] == 0 and st_off["mean_std_ratio"] == 1.0

    # 2. Active w=0.18: exact stdR==1.0, exact mean, 0% prior shrinkage, Na/K mols bit-exact unchanged!
    out_on, st_on = blend_fiora_g3_into_combiner_v2(cv2, fg3, sl_mol, len(mols), weight=0.18, non_nak_mol_mask=mask)
    assert st_on["n_blended"] == 2
    assert st_on["n_skipped_nak"] == 4
    assert st_on["mean_std_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert st_on["max_abs_std_ratio_err"] < 1e-10
    assert st_on["max_mean_err"] < 1e-10
    assert st_on["prior_shrinkage_pct"] == 0.0
    for mi in range(len(mols)):
        idx = sl_mol == mi
        if mask[mi]:
            assert not np.array_equal(out_on[idx], cv2[idx])
            assert float(np.std(out_on[idx])) == pytest.approx(float(np.std(cv2[idx])), abs=1e-10)
            assert float(np.mean(out_on[idx])) == pytest.approx(float(np.mean(cv2[idx])), abs=1e-10)
        else:
            assert np.array_equal(out_on[idx], cv2[idx])

    # 3. Reject negative or >1 weights
    with pytest.raises(ValueError):
        blend_fiora_g3_into_combiner_v2(cv2, fg3, sl_mol, len(mols), weight=-0.05, non_nak_mol_mask=mask)
    with pytest.raises(ValueError):
        blend_fiora_g3_into_combiner_v2(cv2, fg3, sl_mol, len(mols), weight=1.05, non_nak_mol_mask=mask)


def test_prod_score_shortlist_fiora_g3_e2e_stereo_blind_and_cv2_anchor_split(tmp_path: Path) -> None:
    """End-to-end `score_shortlist_fiora_g3` checks non_nak skip, P3 stereo/blind==0, and pre-FG3 mass_vnp anchor split."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.fiora_g3.model import save_checkpoint
    from pipeline.fiora_g3.prod_scorer import blend_fiora_g3_into_combiner_v2, score_shortlist_fiora_g3

    cfg = _tiny_cfg()
    torch.manual_seed(99)
    mdl = FioraG3Model(cfg).eval()
    ckpt = tmp_path / "tiny_fg3_prod.pt"
    save_checkpoint(ckpt, mdl, ema_state=mdl.state_dict(), meta={"epoch": 8, "global_step": 80})

    mols = ["m_mh", "m_na"]
    smis_raw = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "Cc1ccc(O)cc1", "COc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]
    smis_strip = ["CC(O)c1ccccc1", "CC(O)c1ccccc1", "Cc1ccc(O)cc1", "COc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]
    mol_arr = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    rows_arr = np.arange(len(smis_raw), dtype=np.int64)
    short_arr = np.arange(len(smis_raw), dtype=np.int64)

    cand_pq = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"smiles": smis_raw}), preserve_index=False), cand_pq)
    spec_pq = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([
            {
                "molecule_id": "m_mh", "spectrum_id": "s1", "ms2_mzs": [77.039, 105.034],
                "ms2_normalized_intensities": [0.5, 1.0], "adduct": "[M+H]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 123.081, "collision_energy_ev": None,
            },
            {
                "molecule_id": "m_na", "spectrum_id": "s2", "ms2_mzs": [121.029, 163.039],
                "ms2_normalized_intensities": [0.4, 1.0], "adduct": "[M+Na]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 203.032, "collision_energy_ev": 30.0,
            },
        ]), preserve_index=False),
        spec_pq,
    )
    spec_blind_pq = tmp_path / "spectra_blind.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame([
            {
                "molecule_id": "m_mh", "spectrum_id": "s1", "ms2_mzs": [],
                "ms2_normalized_intensities": [], "adduct": "[M+H]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 123.081, "collision_energy_ev": None,
            },
            {
                "molecule_id": "m_na", "spectrum_id": "s2", "ms2_mzs": [],
                "ms2_normalized_intensities": [], "adduct": "[M+Na]+", "ionization_mode": "positive",
                "instrument_type": "timsTOF", "precursor_mz": 203.032, "collision_energy_ev": 30.0,
            },
        ]), preserve_index=False),
        spec_blind_pq,
    )

    def _loader(src: list[str]):
        return lambda _p, idx: np.array([src[int(i)] for i in idx], dtype=object)

    res_raw = score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=_loader(smis_raw), checkpoint=ckpt, weight=0.18, batch_size=4, processes=1,
    )
    res_strip = score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=_loader(smis_strip), checkpoint=ckpt, weight=0.18, batch_size=4, processes=1,
    )
    res_blind = score_shortlist_fiora_g3(
        candidates=cand_pq, spectra=spec_blind_pq, molecules=mols, mol=mol_arr, rows=rows_arr, short=short_arr,
        smiles_loader=_loader(smis_raw), checkpoint=ckpt, weight=0.18, batch_size=4, processes=1,
    )

    # 1. non_nak routing skips [M+Na]+ rows before neural scoring
    assert res_raw["info"]["n_non_nak_mols"] == 1 and res_raw["info"]["n_nak_excluded_mols"] == 1
    assert res_raw["info"]["n_active_rows"] == 3 and res_raw["info"]["n_scored_rows"] == 3
    assert np.all(np.isfinite(res_raw["short_fg3"][:3]))
    assert np.all(np.isnan(res_raw["short_fg3"][3:]))

    # 2. Exact P3 stereo invariance == 0.0 (both across enantiomers and raw vs stripped)
    assert res_raw["short_fg3"][0] == res_raw["short_fg3"][1]
    assert float(np.max(np.abs(res_raw["short_fg3"][:3] - res_strip["short_fg3"][:3]))) == 0.0

    # 3. Exact P3 blind invariance == 0.0 (zero scored rows -> blend is bit-exact no-op)
    assert res_blind["info"]["n_scored_rows"] == 0
    cv2_base = np.array([1.2, 0.5, -0.3, 2.0, -1.0], dtype=np.float64)
    out_blind, st_blind = blend_fiora_g3_into_combiner_v2(
        cv2_base, res_blind["short_fg3"], mol_arr, 2, weight=0.18, non_nak_mol_mask=res_blind["non_nak_mol_mask"]
    )
    assert np.array_equal(out_blind, cv2_base) and st_blind["n_blended"] == 0


def test_phase3_config_profiles_kaggle_upload_and_r2r3_keep1_modes(tmp_path: Path) -> None:
    """Verify Phase-3 config defaults/validation, <1000 line invariant, profiles, kaggle_upload, and KEEP1 r2r3_t30."""
    from types import SimpleNamespace
    import pipeline.config as CFG
    from pipeline.deploy import kaggle_upload as KU
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.paths import ROOT

    # 1. config.py strictly < 1000 lines & defaults OFF
    cfg_lines = (ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py has {len(cfg_lines)} lines >= 1000"
    assert CFG.SPEC_BY_KEY["fiora_g3_checkpoint"].default is None
    assert CFG.SPEC_BY_KEY["fiora_g3_weight"].default == 0.0

    # 2. Cross-option validation
    with pytest.raises(ValueError, match="fiora_g3_checkpoint"):
        CFG.PipelineConfig(fiora_g3_weight=0.18).validate(resolve_paths=False)
    with pytest.raises(ValueError, match="spectral_combiner_v2"):
        CFG.PipelineConfig(fiora_g3_checkpoint="fiora_g3_s15_best.pt", fiora_g3_weight=0.18).validate(resolve_paths=False)
    with pytest.raises(ValueError):
        CFG.PipelineConfig(
            spectral_combiner_v2="combiner_v2.json", fiora_g3_checkpoint="fiora_g3_s15_best.pt", fiora_g3_weight=-0.1
        ).validate(resolve_paths=False)
    with pytest.raises(ValueError):
        CFG.PipelineConfig(
            spectral_combiner_v2="combiner_v2.json", fiora_g3_checkpoint="fiora_g3_s15_best.pt", fiora_g3_weight=1.2
        ).validate(resolve_paths=False)

    # 3. Both opt-in profiles load cleanly in local & kaggle modes with hard S5 intact
    for prof_name, exp_mv_mode in (
        ("w29a_0508_w30a_fg3_r2r3_k1", "v2_u3b2_c1_r2r3_t30_k25"),
        ("w29a_0508_w30a_fg3_sufmax_k1", "v2_u3b2_c1_sufmax2_k1"),
    ):
        loc = CFG.PipelineConfig.from_profile(prof_name, kaggle_mode=False)
        kag = CFG.PipelineConfig.from_profile(prof_name, kaggle_mode=True)
        assert loc.fiora_g3_weight == pytest.approx(0.18)
        assert kag.fiora_g3_weight == pytest.approx(0.18)
        assert kag.fiora_g3_checkpoint == "fiora_g3_s15_best.pt"
        assert loc.fiora_v2_weight == pytest.approx(0.14)
        assert loc.mass_vnp_mode == exp_mv_mode
        assert loc.library_promotion_guard is None  # hard S5 intact, NO w22b!

    # 4. kaggle_upload.fiora_g3_bundle_files
    fake_ckpt = tmp_path / "fiora_g3_s15_best.pt"
    fake_ckpt.write_bytes(b"pt")
    assert KU.fiora_g3_bundle_files(SimpleNamespace(fiora_g3_checkpoint=str(fake_ckpt))) == [
        f"{fake_ckpt}:fiora_g3_s15_best.pt"
    ]
    assert KU.fiora_g3_bundle_files(SimpleNamespace(fiora_g3_checkpoint=None)) == []
    with pytest.raises(SystemExit, match="fiora_g3_checkpoint file does not exist"):
        KU.fiora_g3_bundle_files(SimpleNamespace(fiora_g3_checkpoint=str(tmp_path / "missing.pt")))

    # 5. mass_vnp KEEP1 r2r3_t30 C1 modes (`v2_u2_c1_r2r3_t30_k25` & `v2_u3b2_c1_r2r3_t30_k25`)
    for mode_name, exp_u3 in (("v2_u2_c1_r2r3_t30_k25", False), ("v2_u3b2_c1_r2r3_t30_k25", True)):
        mn, mp = MV.resolve_mode_params(mode_name)
        assert mn == mode_name
        assert mp["v2"] is True and mp["u2"] is True and mp["c1_scorer"] is True
        assert bool(mp.get("u3_b2", False)) is exp_u3
        assert bool(mp.get("sufmax", False)) is False
        assert mp["allow_rank1"] is False
        assert mp["k2"] == 2 and mp["tau2"] == pytest.approx(3.0)
        assert mp["k3"] == 1 and mp["tau3"] == pytest.approx(3.0)

    # Strict KEEP1 placement lock on place_mass_vnp_keep1 (even with huge virtual score!)
    db_keys = [f"DB{i}" for i in range(10)]
    db_neural = [5.0 - 0.5 * i for i in range(10)]
    vcands = [
        {"comp_key": "V1", "s_neural_virt": 99.0, "score_p2": 99.0, "smiles": "CCO"},
        {"comp_key": "V2", "s_neural_virt": 98.0, "score_p2": 98.0, "smiles": "CCC"},
    ]
    slots, pinfo = MV.place_mass_vnp_keep1(
        db_keys, db_neural, vcands, lib_max=0.1, lib_gate=0.80,
        k2=2, tau2=3.0, k3=1, tau3=3.0, score_key="score_p2", neural_key="s_neural_virt",
    )
    assert slots[0] == ("db", 0)  # hard KEEP1!
    assert pinfo["n_inserted"] == 2
    assert pinfo["n_r2"] == 2 and pinfo["n_r3"] == 0


def test_fusion_apply_combiner_v2_fiora_g3_preserves_mass_vnp_anchor_scale(tmp_path: Path) -> None:
    """Verify `apply_combiner_v2_and_aprior` blends FIORA-G3 into `new_sp_short`/`s['score']` while keeping
    `cv2_pre_w13c1_sp_short` at the exact pre-FG3 `combiner_v2` scale for `mass_vnp` DB anchors."""
    from pipeline.isomer_rank import fusion
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.paths import ROOT

    cv2_path = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
    cv2_cfg, _ = scv2.load_config(cv2_path)

    rng = np.random.default_rng(77)
    n_mol = 2
    mol = np.repeat(np.arange(n_mol, dtype=np.int64), 6)
    short = np.arange(len(mol), dtype=np.int64)
    prior = rng.normal(0.0, 1.0, len(mol))
    formula = rng.normal(0.0, 0.5, len(mol))
    sp_base = rng.normal(0.0, 1.5, len(mol))
    scores = {
        "cosine": rng.normal(0.5, 0.2, len(mol)),
        "glacier": rng.normal(0.5, 0.2, len(mol)),
    }
    spec = {"mol": np.array([0, 1], dtype=np.int64), "adduct": np.array(["[M+H]+", "[M+Na]+"], dtype=object), "polarity": np.array(["positive", "positive"], dtype=object), "mz": [np.array([100.0]), np.array([100.0])]}

    def _run_once(with_fg3: bool):
        s: dict = {
            "spectral": sp_base.copy(),
            "simulated": np.zeros(len(mol)),
            "fragment": np.zeros(len(mol)),
            "analogue": np.zeros(len(mol)),
            "formula": formula.copy(),
            "score": prior + formula + sp_base,
        }
        if with_fg3:
            s["_fiora_g3_pending"] = {
                "short_fg3": np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]),
                "non_nak_mol_mask": np.array([True, False], dtype=bool),
                "weight": 0.18,
                "info": {
                    "active": True, "weight": 0.18, "metric": "hybrid", "routing": "non_nak",
                    "device": "cpu", "seconds": 0.01,
                },
            }
        cv2_out: dict = {}
        info, _ = fusion.apply_combiner_v2_and_aprior(
            combiner_v2_cfg=cv2_cfg, combiner_v2_path=cv2_path, combiner_v2_sha="deadbeef",
            s=s, prior=prior, total=(prior + formula + sp_base), mol=mol, short=short, n_mol=n_mol,
            spec=spec, scores=scores, raw_ranker_cos_before_flare=scores["cosine"],
            raw_glacier_before_iceberg=scores["glacier"], raw_fl_v1_short=None, raw_fl_v2_short=None,
            raw_ice_short=None, without_cosine=np.zeros(n_mol, dtype=bool),
            aprior_centered_short=None, aprior_weight=None, cv2_out=cv2_out, log=lambda *_: None,
        )
        return s, cv2_out, info

    s_off, out_off, info_off = _run_once(False)
    s_on, out_on, info_on = _run_once(True)

    # 1. `cv2_pre_w13c1_sp_short` is BIT-EXACT identical to OFF (exact `mass_vnp` DB anchor parity!)
    assert np.array_equal(out_on["cv2_pre_w13c1_sp_short"], out_off["new_sp_short"])
    # 2. Non-Na/K mol (mi=0) updated with exact stdR==1.0; Na/K mol (mi=1) bit-exact unchanged!
    assert not np.array_equal(out_on["new_sp_short"][:6], out_off["new_sp_short"][:6])
    assert np.array_equal(out_on["new_sp_short"][6:], out_off["new_sp_short"][6:])
    assert np.array_equal(s_on["score"][6:], s_off["score"][6:])
    assert "fiora_g3" in info_on and "fiora_g3" not in info_off
    assert info_on["fiora_g3"]["n_blended"] == 1 and info_on["fiora_g3"]["n_skipped_nak"] == 1
    assert info_on["fiora_g3"]["max_abs_std_ratio_err"] < 1e-10




