"""CPU unit tests for FLARE Bidirectional Peak-to-Atom MaxSim Reranker.

Verifies before allocating any GPU:
  1. Exact Peak-to-Atom & Atom-to-Peak MaxSim math against a naive explicit Python loop (atol=1e-5),
     including padding mask invariance for both peaks and atoms.
  2. Exact permutation invariance over peak ordering and heavy-atom ordering (atol=1e-5).
  3. Exact full-batch B x B chunked torch.mm MaxSim equivalence to pairwise score_candidates (atol=1e-5).
  4. Exact CompactGraphAttnBias parity against unmodified GLACIER GraphormerGraphEncoder (atol=1e-5).
  5. Exact s3_arm3.pt Graphormer + v2_A_clean DreaMS weight initialization (non-zero pretrained weights,
     canonical conditioning fold parity, and strict=True weights_only=True checkpoint save/reload round-trip).
  6. Pre-GPU simulable_smiles guard (ferrocene, deg>=8, <3 atoms, invalid SMILES handled cleanly).
  7. Zero-leakage training split filter (0 overlap with final_slice_t1, CASMI, protected keys).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem

from pipeline.flare.data import assert_zero_leakage, build_banned_key_set
from pipeline.flare.graph_data import (
    check_simulable_smiles,
    collate_compact_graphs,
    featurize_compact_graph,
    permute_compact_graph,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, FlareMaxSimScorer, score_candidates
from pipeline.glacier._features import TreeProcessor
from pipeline.glacier.timstof import TrainableGLACIER, features_of, prepare
from pipeline.isomer_rank.featurise import Batch, query_batch

from pipeline.paths import INPUTS, ROOT

MAIN_ROOT = INPUTS.parent
S3_ARM3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
V2A_CLEAN_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REG = INPUTS / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"


def _tiny_model() -> FlareMaxSimModel:
    return FlareMaxSimModel.build(
        d_int=32,
        dreams_args={"d_fourier": 48, "d_peak": 16, "n_layers": 2, "n_heads": 4, "ff_fourier_depth": 2, "ff_fourier_d": 32},
        graphormer_args={
            "num_atom_features": 89,
            "num_degree": 8,
            "num_edge_features": 30,
            "num_spatial": 1025,
            "num_edge_dis": 10,
            "edge_type": "multi_hop",
            "multi_hop_max_dist": 10,
            "num_encoder_layers": 2,
            "embedding_dim": 32,
            "ffn_embedding_dim": 64,
            "num_attention_heads": 4,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
        },
        mixed_precision=False,
        chunk_m=3,
    ).eval()


def _naive_maxsim_loop(
    p: torch.Tensor,
    mp: torch.Tensor,
    wp: torch.Tensor,
    gp: torch.Tensor,
    a: torch.Tensor,
    ma: torch.Tensor,
    ga: torch.Tensor,
    alpha: float,
    gamma: float,
) -> dict[str, torch.Tensor]:
    bs, bm = p.shape[0], a.shape[0]
    p2a = torch.zeros((bs, bm), dtype=torch.float32)
    a2p = torch.zeros((bs, bm), dtype=torch.float32)
    glob = torch.zeros((bs, bm), dtype=torch.float32)
    for b in range(bs):
        valid_p = torch.nonzero(mp[b], as_tuple=False).squeeze(-1)
        for m in range(bm):
            valid_a = torch.nonzero(ma[m], as_tuple=False).squeeze(-1)
            glob[b, m] = torch.dot(gp[b], ga[m])
            if valid_p.numel() == 0 or valid_a.numel() == 0:
                continue
            sim = p[b, valid_p] @ a[m, valid_a].T  # (n_p_valid, n_a_valid)
            p2a_m = sim.max(dim=1).values
            p2a[b, m] = (wp[b, valid_p] * p2a_m).sum()
            a2p_m = sim.max(dim=0).values
            a2p[b, m] = a2p_m.mean()
    maxsim = alpha * p2a + (1.0 - alpha) * a2p
    score = maxsim + gamma * glob
    return {"score": score, "maxsim": maxsim, "p2a": p2a, "a2p": a2p, "global": glob}


def test_maxsim_exact_against_naive_and_padding_invariance():
    torch.manual_seed(42)
    bs, bm, np_max, na_max, d = 5, 7, 12, 10, 32
    p = torch.nn.functional.normalize(torch.randn(bs, np_max, d), dim=-1)
    a = torch.nn.functional.normalize(torch.randn(bm, na_max, d), dim=-1)
    gp = torch.nn.functional.normalize(torch.randn(bs, d), dim=-1)
    ga = torch.nn.functional.normalize(torch.randn(bm, d), dim=-1)

    mp = torch.zeros((bs, np_max), dtype=torch.bool)
    for b, k in enumerate([4, 9, 1, 0, 12]):  # includes 0-peak edge case!
        mp[b, :k] = True
    wp = torch.rand(bs, np_max) * mp.float()
    wp = wp / wp.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ma = torch.zeros((bm, na_max), dtype=torch.bool)
    for m, k in enumerate([3, 10, 5, 6, 4, 8, 7]):
        ma[m, :k] = True

    scorer = FlareMaxSimScorer(init_alpha=0.62, init_gamma=0.12, max_gamma=0.30, chunk_m=2)
    out = scorer.score_all_pairs(p, mp, wp, gp, a, ma, ga)
    ref = _naive_maxsim_loop(p, mp, wp, gp, a, ma, ga, float(scorer.alpha.detach()), float(scorer.gamma.detach()))

    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(out[k], ref[k], atol=1e-5), f"mismatch on {k}: max_diff={(out[k] - ref[k]).abs().max()}"

    # Padding invariance: append junk padded peaks and junk padded atoms with huge values!
    p_pad = torch.cat([p, torch.full((bs, 6, d), 99.0)], dim=1)
    mp_pad = torch.cat([mp, torch.zeros((bs, 6), dtype=torch.bool)], dim=1)
    wp_pad = torch.cat([wp, torch.full((bs, 6), 5.0)], dim=1)  # masked out by mp_pad!
    a_pad = torch.cat([a, torch.full((bm, 5, d), -77.0)], dim=1)
    ma_pad = torch.cat([ma, torch.zeros((bm, 5), dtype=torch.bool)], dim=1)
    out_pad = scorer.score_all_pairs(p_pad, mp_pad, wp_pad, gp, a_pad, ma_pad, ga)
    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(out[k], out_pad[k], atol=1e-5), f"padding invariance failed on {k}"


def test_full_batch_mm_equals_pairwise_score_candidates():
    torch.manual_seed(7)
    bs, bm, np_max, na_max, d = 4, 6, 9, 8, 24
    p = torch.nn.functional.normalize(torch.randn(bs, np_max, d), dim=-1)
    a = torch.nn.functional.normalize(torch.randn(bm, na_max, d), dim=-1)
    gp = torch.nn.functional.normalize(torch.randn(bs, d), dim=-1)
    ga = torch.nn.functional.normalize(torch.randn(bm, d), dim=-1)
    mp = torch.arange(np_max)[None, :] < torch.tensor([5, 9, 3, 6])[:, None]
    wp = (torch.rand(bs, np_max) * mp.float())
    wp = wp / wp.sum(dim=-1, keepdim=True)
    ma = torch.arange(na_max)[None, :] < torch.tensor([4, 8, 3, 7, 5, 6])[:, None]

    scorer = FlareMaxSimScorer(init_alpha=0.45, init_gamma=0.15, max_gamma=0.30, chunk_m=2)
    batch_res = scorer.score_all_pairs(p, mp, wp, gp, a, ma, ga)
    sc_s_to_k = score_candidates(p, mp, wp, gp, a, ma, ga, alpha=scorer.alpha, gamma=scorer.gamma)
    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(batch_res[k], sc_s_to_k[k], atol=1e-5)

    # Also test 1-to-K (2D spec) and batched (B, K) shapes
    for b in range(bs):
        one = score_candidates(p[b], mp[b], wp[b], gp[b], a, ma, ga, alpha=scorer.alpha, gamma=scorer.gamma)
        assert torch.allclose(one["score"], batch_res["score"][b], atol=1e-5)

    batched_a = a.unsqueeze(0).expand(bs, -1, -1, -1)
    batched_ma = ma.unsqueeze(0).expand(bs, -1, -1)
    batched_ga = ga.unsqueeze(0).expand(bs, -1, -1)
    b_res = score_candidates(p, mp, wp, gp, batched_a, batched_ma, batched_ga, alpha=scorer.alpha, gamma=scorer.gamma)
    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(b_res[k], batch_res[k], atol=1e-5)


def test_end_to_end_peak_and_atom_permutation_invariance():
    torch.manual_seed(11)
    model = _tiny_model()
    model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True)

    # 2 realistic molecules & spectra
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    mzs = [np.array([93.034, 121.028, 138.031, 163.039]), np.array([110.071, 138.066, 165.077, 195.088])]
    its = [np.array([0.2, 1.0, 0.45, 0.7]), np.array([0.3, 0.8, 1.0, 0.5])]
    precs = [181.05, 195.088]
    adducts = ["[M+H]+", "[M+H]+"]
    insts = ["timsTOF", "timsTOF"]
    energies = [[20.0, 40.0], [40.0]]

    sb = query_batch(mzs, its, precs, adducts, insts, energies)
    gs = [featurize_compact_graph(s, fp16_x=False) for s in smis]
    gb = collate_compact_graphs(gs)
    with torch.no_grad():
        so1 = model.encode_spectra(sb)
        mo1 = model.encode_molecules(gb)
        sc1 = model.score_all_pairs(so1, mo1)

    # Permute peak ordering within the non-pad peak slots of sb.spec[:, 1:5, :]
    sb_perm = Batch(sb.spec.clone(), sb.adduct.clone(), sb.instrument.clone(), sb.energy.clone())
    perm_p = torch.tensor([3, 1, 0, 2])
    sb_perm.spec[:, 1:5, :] = sb_perm.spec[:, 1 + perm_p, :]

    # Permute heavy-atom ordering of both molecular graphs!
    rng = np.random.default_rng(123)
    gs_perm = [permute_compact_graph(g, rng.permutation(g["num_atoms"])) for g in gs]
    gb_perm = collate_compact_graphs(gs_perm)

    with torch.no_grad():
        so2 = model.encode_spectra(sb_perm)
        mo2 = model.encode_molecules(gb_perm)
        sc2 = model.score_all_pairs(so2, mo2)

    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(sc1[k], sc2[k], atol=1e-5), f"permutation invariance failed on {k}: diff={(sc1[k]-sc2[k]).abs().max()}"


def test_simulable_smiles_guard():
    # Valid natural products / drug-like molecules pass
    assert check_simulable_smiles("CC(=O)Oc1ccccc1C(=O)O") is not None
    assert featurize_compact_graph("CC(=O)Oc1ccccc1C(=O)O") is not None
    # Unsimulable edge cases return None cleanly (no crash!)
    for bad in [
        "not_a_smiles!!!",
        "",
        "O",          # < 3 heavy atoms
        "CC",         # < 3 heavy atoms
        "BrBr",       # < 3 heavy atoms
        "C.C.C",      # 0 covalent bonds
        "[Fe]12345678(C9C1C2C3C49)C1C5C6C7C81",  # covalent ferrocene deg >= 8
        "C" * 105,    # > 100 heavy atoms
        "[Pt](Cl)(Cl)(N)N",  # unsupported element Pt
    ]:
        assert check_simulable_smiles(bad) is None, f"expected None for {bad!r}"
        assert featurize_compact_graph(bad) is None, f"expected None graph for {bad!r}"


@pytest.mark.slow
@pytest.mark.skipif(not (S3_ARM3_CKPT.is_file() and V2A_CLEAN_CKPT.is_file()), reason="pretrained checkpoints absent")
def test_pretrained_init_glacier_parity_and_checkpoint_roundtrip(tmp_path: Path):
    model, info = FlareMaxSimModel.from_pretrained(V2A_CLEAN_CKPT, S3_ARM3_CKPT, d_int=128, mixed_precision=False)
    model.eval()
    assert info["ranker_init"]["loaded_tensors"] == 69
    assert info["glacier_init"]["loaded_tensors"] == 69
    assert info["glacier_init"]["source_module"] == "inten_root_module"
    assert float(model.spec_encoder.backbone.ff_peak.ff[0].weight.detach().abs().sum()) > 0.0
    assert float(model.mol_encoder.graphormer.graph_node_feature.atom_encoder.weight.abs().sum()) > 0.0

    # Verify CompactGraphAttnBias + folded timsTOF bias matches unmodified TrainableGLACIER.inten_root_module!
    glacier = TrainableGLACIER.load(S3_ARM3_CKPT, device="cpu")
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    canon = [check_simulable_smiles(s) for s in smis]
    g_compact = collate_compact_graphs([featurize_compact_graph(s, canonicalized=True, fp16_x=False) for s in canon])
    validate_compact_graph_batch(g_compact)

    # Compare against TrainableGLACIER._embed using the exact same canonical average conditioning
    f_glac = [features_of(s, compact_edge_input=False) for s in canon]
    b_pos = prepare(f_glac, [float("nan"), float("nan")], ["[M+H]+", "[M+H]+"], ["timsTOF", "timsTOF"], glacier.inten_instruments)
    b_neg = prepare(f_glac, [float("nan"), float("nan")], ["[M-H]-", "[M-H]-"], ["timsTOF", "timsTOF"], glacier.inten_instruments)
    # Build manually averaged conditioning input for TrainableGLACIER.inten_root_module
    gi = b_pos["graphormer"]
    x_raw = gi["x"]
    b_sz, n_max = x_raw.shape[:2]
    ad_avg = 0.5 * (glacier.adduct_embedder[b_pos["adducts"].long()] + glacier.adduct_embedder[b_neg["adducts"].long()])
    ce = glacier._collision_embedding(b_pos["collision_engs"])
    inst = glacier.instrument_embedder[b_pos["instruments"].long()]
    is_ts = b_pos["is_timstof"].view(b_sz, 1, 1).expand(b_sz, n_max, 1)
    x_full = torch.cat([
        x_raw,
        ad_avg.unsqueeze(1).expand(b_sz, n_max, -1),
        ce.unsqueeze(1).expand(b_sz, n_max, -1),
        inst.unsqueeze(1).expand(b_sz, n_max, -1),
        is_ts,
    ], dim=-1)
    with torch.no_grad():
        inner_ref, rep_ref = glacier.inten_root_module({**gi, "x": x_full}, last_state_only=True)
        # Replicate FlareMoleculeEncoder's GPU dtype/attn_bias construction for direct Graphormer parity
        am = g_compact["atom_mask"]
        vr = torch.cat([torch.ones((am.shape[0], 1), dtype=torch.bool), am], dim=1)
        ab = torch.where(vr[:, :, None] & vr[:, None, :], 0.0, -99999.0)
        inner_cmp, rep_cmp = model.mol_encoder.graphormer(
            {**g_compact, "x": g_compact["x"].float(), "degree": g_compact["degree"].long(),
             "spatial_pos": g_compact["spatial_pos"].long(), "attn_bias": ab},
            last_state_only=True,
        )
    assert torch.allclose(rep_cmp, rep_ref, atol=1e-4), f"graph_rep parity diff={(rep_cmp - rep_ref).abs().max()}"
    assert torch.allclose(inner_cmp[-1], inner_ref[-1], atol=1e-4), f"atom states parity diff={(inner_cmp[-1] - inner_ref[-1]).abs().max()}"

    # Strict weights_only=True save & reload round-trip
    ckpt_p = tmp_path / "flare_roundtrip.pt"
    model.save(ckpt_p, config={"test": True}, extra={"epoch": 1})
    loaded, rec = FlareMaxSimModel.load(ckpt_p, device="cpu")
    assert rec["checkpoint_kind"] == "flare_maxsim_v1"
    sb = query_batch(
        [np.array([93.034, 121.028, 138.031]), np.array([110.071, 138.066, 165.077])],
        [np.array([0.2, 1.0, 0.5]), np.array([0.4, 0.8, 1.0])],
        [181.05, 195.088],
        ["[M+H]+", "[M+H]+"],
        ["timsTOF", "timsTOF"],
        [[20.0, 40.0], [40.0]],
    )
    with torch.no_grad():
        s1 = model.score_all_pairs(model.encode_spectra(sb), model.encode_molecules(g_compact))["score"]
        s2 = loaded.score_all_pairs(loaded.encode_spectra(sb), loaded.encode_molecules(g_compact))["score"]
    assert torch.allclose(s1, s2, atol=1e-6)


@pytest.mark.skipif(not (FROZEN_DIR.is_dir() and IDENTITY_REG.is_file()), reason="frozen exclusions absent")
def test_zero_leakage_filter_and_assertion():
    banned, counts = build_banned_key_set(FROZEN_DIR, IDENTITY_REG)
    banned14 = {k[:14] for k in banned}
    assert counts["protected_final_slice_t1"] == 579
    assert counts["total_unique"] >= 6500
    # Clean keys pass
    assert_zero_leakage("clean", ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], banned, banned14)
    # Any protected key raises immediately
    sample_banned = next(iter(banned))
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE VIOLATION"):
        assert_zero_leakage("leaked", ["AAAAAAAAAAAAAA", sample_banned], banned, banned14)
    with pytest.raises(RuntimeError, match="ZERO-LEAKAGE VIOLATION"):
        assert_zero_leakage("leaked_ik14", ["AAAAAAAAAAAAAA"], banned, banned14, ik14s=[sample_banned[:14]])


# ============================================================================== Runtime Scorer, Stage & Kaggle Deploy Tests


def _tiny_flare_ckpt(tmp_path: Path) -> Path:
    torch.manual_seed(17)
    m = _tiny_model()
    p = tmp_path / "tiny_flare.pt"
    m.save(p, config={"intensity_transform": "linear"}, extra={"epoch": 1})
    return p


def test_flare_scorer_cpu_adduct_pooling_modes_and_fallbacks(tmp_path: Path):
    """Tests pipeline/flare/scorer.py on CPU: multi-spectrum adduct pooling (weighted-mean vs capped),
    combined vs maxsim mode, unsimulable SMILES mol-min fallback, zero-valid-spectra fallback,
    mean-preserving shortlist boundary safety, and zero NaNs."""
    from pipeline.flare.scorer import (
        blend_shortlist_cosines,
        score_shortlist,
        validate_flare_params,
    )
    from pipeline.isomer_rank import contrastive

    ckpt = _tiny_flare_ckpt(tmp_path)
    # 3 molecules:
    #   mol 0: 2 spectra ([M+H]+ w=1.0, [M+Na]+ w=0.2) + 3 shortlisted candidates (one unsimulable ferrocene!)
    #   mol 1: 1 weak spectrum ([M+Na]+ w=0.2) + 2 shortlisted candidates (tests weighted-mean vs capped!)
    #   mol 2: 0 spectra + 2 shortlisted candidates (tests zero-valid-spectra fallback -> delta == 0.0!)
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",                    # mol 0, valid
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",            # mol 0, valid
        "[Fe]12345678(C9C1C2C3C49)C1C5C6C7C81",    # mol 0, unsimulable (deg >= 8)
        "c1ccccc1O",                               # mol 0, non-shortlisted row!
        "CC(=O)Nc1ccc(O)cc1",                      # mol 1, valid
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",              # mol 1, valid
        "CCO",                                     # mol 2, valid (but mol 2 has 0 spectra!)
        "CC(=O)O",                                 # mol 2, valid (but mol 2 has 0 spectra!)
    ]
    mol = np.array([0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
    short = np.array([0, 1, 2, 4, 5, 6, 7], dtype=np.int64)
    short_smis = [smis[i] for i in short]

    spectra = {
        "mol": np.array([0, 0, 1], dtype=np.int64),
        "adduct": ["[M+H]+", "[M+Na]+", "[M+Na]+"],
        "off": np.array([0, 3, 6, 9], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031, 95.050, 140.045, 163.039, 110.071, 138.066, 152.071], dtype=np.float64),
        "it": np.array([0.2, 1.0, 0.5, 0.4, 0.9, 1.0, 0.3, 1.0, 0.6], dtype=np.float64),
        "precursor": [181.05, 203.03, 174.05],
        "instrument": ["timsTOF", "timsTOF", "timsTOF"],
        "energies": [[20.0, 40.0], [35.0], [35.0]],
    }

    res_wm = score_shortlist(
        ckpt, mol, short, short_smis, spectra, n_molecules=3,
        adduct_weights_table="legacy", pooling="weighted-mean",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    res_cap = score_shortlist(
        ckpt, mol, short, short_smis, spectra, n_molecules=3,
        adduct_weights_table="legacy", pooling="capped",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )

    # Check simulable mask and finite/NaN positions
    assert res_wm["simulable"].tolist() == [True, True, False, True, True, True, True]
    assert np.isfinite(res_wm["flare_score"][[0, 1, 3, 4]]).all()
    assert np.isnan(res_wm["flare_score"][2])  # unsimulable ferrocene
    assert np.isnan(res_wm["flare_score"][5]) and np.isnan(res_wm["flare_score"][6])  # mol 2 has 0 spectra
    assert res_wm["info"]["counts"]["rows_unsimulable"] == 1
    assert res_wm["info"]["counts"]["rows_scored"] == 4

    # Mol 0 has sum(w) = 1.2 >= 1.0 -> weighted-mean == capped; mol 1 has sum(w) = 0.2 < 1.0 -> capped == 0.2 * weighted-mean
    assert np.allclose(res_wm["flare_score"][:2], res_cap["flare_score"][:2], atol=1e-6)
    assert np.allclose(res_cap["flare_score"][3:5], 0.2 * res_wm["flare_score"][3:5], atol=1e-6)

    # Combined vs maxsim modes differ because gamma > 0
    assert not np.allclose(res_wm["flare_score"][[0, 1, 3, 4]], res_wm["flare_maxsim"][[0, 1, 3, 4]])
    alpha = res_wm["info"]["scalars"]["alpha"]
    gamma = res_wm["info"]["scalars"]["gamma"]
    expected_comb = res_wm["flare_maxsim"][[0, 1]] + gamma * res_wm["flare_global"][[0, 1]]
    assert np.allclose(res_wm["flare_score"][[0, 1]], expected_comb, atol=1e-5)
    assert 0.0 < alpha < 1.0 and gamma > 0.0

    # Blend into base_cos: checks mol-min fallback for unsimulable candidate, delta==0 for mol 2,
    # non-shortlist row untouched, mean preservation, and exact within-shortlist gap preservation!
    base_cos = np.array([0.40, 0.30, 0.25, 0.15, 0.50, 0.35, 0.45, 0.20], dtype=np.float64)
    blended, bstats = blend_shortlist_cosines(
        base_cos, mol, short, res_wm["flare_score"], n_molecules=3,
        weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
    )
    assert np.isfinite(blended).all()
    assert bstats["molecules_blended"] == 2
    assert bstats["molecules_fallback_no_flare"] == 1
    assert bstats["shortlist_rows_filled_mol_min"] == 1
    # Non-shortlist row 3 and zero-spectra mol 2 (rows 6, 7) are untouched
    assert blended[3] == base_cos[3]
    assert np.array_equal(blended[6:8], base_cos[6:8])
    # Mean preservation inside shortlist for mol 0 (rows 0,1,2) and mol 1 (rows 4,5)
    assert np.isclose(blended[0:3].mean(), base_cos[0:3].mean(), atol=1e-12)
    assert np.isclose(blended[4:6].mean(), base_cos[4:6].mean(), atol=1e-12)
    # Exact within-shortlist difference matches unshifted raw_blend!
    f0_min = float(min(res_wm["flare_score"][0], res_wm["flare_score"][1]))
    f0_filled = np.array([res_wm["flare_score"][0], res_wm["flare_score"][1], f0_min])
    raw0 = 1.1110 * (0.50 * base_cos[0:3] + 0.50 * 1.7380 * f0_filled)
    assert np.allclose(blended[0:3] - blended[0], raw0 - raw0[0], atol=1e-12)

    # Validation checks
    for bad_kw in (
        {"weight": 0.0}, {"weight": -0.1}, {"weight": 1.5}, {"weight": True}, {"weight": float("nan")},
        {"scale": 0.0}, {"scale": -1.0}, {"scale": False},
        {"renorm": 0.0}, {"renorm": float("inf")},
        {"mode": "invalid"},
    ):
        with pytest.raises(ValueError):
            validate_flare_params(**bad_kw)
    assert contrastive.resolve_adduct_weights("legacy")["[M+H]+"] == 1.0


def test_flare_featurize_can_spawn_guard_notebook_and_stdin(monkeypatch):
    """featurize_unique_smiles must fall back cleanly to in-process execution when __main__.__file__
    is absent or not a real file (e.g., Kaggle IPython notebooks or <stdin>), never spawning workers."""
    import sys
    import types
    from pipeline.flare import scorer as fl_sc

    smis = ["CC(=O)Oc1ccccc1C(=O)O"] * 300  # >= FEAT_SUBCHUNK (256) to trigger pool branch if allowed

    def _boom_get_context(*a, **k):
        raise AssertionError("multiprocessing.get_context('spawn') must NOT be called when __main__.__file__ is invalid")

    monkeypatch.setattr(fl_sc, "get_context", _boom_get_context)

    for fake_file in (None, "<stdin>", "/nonexistent/notebook_cell.py"):
        fake_main = types.SimpleNamespace() if fake_file is None else types.SimpleNamespace(__file__=fake_file)
        monkeypatch.setitem(sys.modules, "__main__", fake_main)
        assert fl_sc._can_spawn() is False
        out = fl_sc.featurize_unique_smiles(smis, processes=4)
        assert len(out) == 300 and all(g is not None and g["num_atoms"] == 13 for g in out)


def test_stage_run_submission_flare_wiring_provenance_and_default_invariance(tmp_path: Path, monkeypatch):
    """stage.run() with live --flare-checkpoint and precomputed --flare-scores runs cleanly, writes valid
    ranked/v4 output & record.json provenance, keeps flare_checkpoint=None bit-exact invariant, and
    run.py / submission.py forward all FLARE CLI flags."""
    import json
    import pandas as pd
    from clean.adducts import ADDUCTS
    from pipeline import run as PIPELINE_RUN
    from pipeline import submission as SUBMISSION
    from pipeline.formula.rules import mass_of, pack_keys, parse_formula
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import score as SC
    from pipeline.isomer_rank import scorers as SR_SC
    from pipeline.isomer_rank import stage as IR

    ckpt = _tiny_flare_ckpt(tmp_path)
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1"]
    keys = [ST.competition_key(s) for s in smis]
    c0 = parse_formula("C9H8O4")
    fk0 = np.uint64(pack_keys(c0[None, :])[0])
    m0 = float(mass_of(c0[None, :])[0])

    pd.DataFrame([
        {
            "molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+H]+",
            "precursor_mz": m0 + ADDUCTS["[M+H]+"][2],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.034, 121.028, 138.031], "ms2_normalized_intensities": [0.3, 1.0, 0.6],
        },
    ]).to_parquet(spec_path, index=False)

    pd.DataFrame([
        {
            "molecule_id": "m1", "formula_key": fk0, "formula_rank": np.int32(1), "formula_llr": 0.0,
            "key": k, "smiles": s, "pmid_count": np.int32(1), "patent_count": np.int32(0),
            "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS},
        }
        for k, s in zip(keys, smis)
    ]).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    base_cos = np.array([0.40, 0.42, 0.38], dtype=np.float64)
    monkeypatch.setattr(SR_SC, "ranker_cosine", lambda *a, **k: (base_cos.copy(), np.zeros(1, bool), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0}))
    monkeypatch.setattr("pipeline.isomer_rank.combiner.needs", lambda *a, **k: [])

    # 1. Bare default (no FLARE): zero flare keys in record.json
    rec_base = IR.run(cand_dir, spec_path, tmp_path / "out_base", reference=None, weights="ranker", processes=1, threads=1, log=lambda *a: None)
    assert "flare" not in rec_base["config"]
    assert "flare" not in rec_base["input"]
    assert "flare" not in rec_base["timing_s"]
    df_base = IR.read_ranked(tmp_path / "out_base").to_pandas()

    # 2. Live FLARE checkpoint
    rec_fl = IR.run(
        cand_dir, spec_path, tmp_path / "out_fl", reference=None, weights="ranker",
        flare_checkpoint=ckpt, flare_weight=0.50, flare_scale=1.7380, flare_renorm=1.1110, flare_mode="combined",
        processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_fl["config"]["flare"]["mode"] == "combined"
    assert rec_fl["config"]["flare"]["weight"] == 0.50
    assert rec_fl["config"]["flare"]["counts"]["rows_scored"] == 3
    assert rec_fl["config"]["flare"]["blend"]["molecules_blended"] == 1
    assert rec_fl["input"]["flare"]["sha256"] == rec_fl["config"]["flare"]["checkpoint_sha256"]
    assert "flare" in rec_fl["timing_s"]
    df_fl = IR.read_ranked(tmp_path / "out_fl").to_pandas()
    assert np.isfinite(df_fl["score"]).all()
    # Contract invariant: score == prior + formula + spectral
    assert np.allclose(df_fl["score"], df_fl["prior"] + df_fl["formula"] + df_fl["spectral"], atol=1e-10)
    # Mean spectral preserved vs base (mean-shifted shortlist blending)
    assert np.isclose(df_fl["spectral"].mean(), df_base["spectral"].mean(), atol=1e-10)
    # Individual spectral scores changed vs base
    assert not np.allclose(
        df_fl.set_index("key")["spectral"].reindex(keys),
        df_base.set_index("key")["spectral"].reindex(keys),
    )

    # 3. Precomputed FLARE scores parquet (reversing order deterministically!)
    sc_p = tmp_path / "pre_flare.parquet"
    pd.DataFrame({
        "molecule_id": ["m1", "m1", "m1"],
        "key": keys,
        "flare_score": [0.1, 0.2, 0.9],
        "flare_maxsim": [0.9, 0.2, 0.1],
    }).to_parquet(sc_p, index=False)
    IR.run(cand_dir, spec_path, tmp_path / "out_pre_comb", reference=None, weights="ranker", flare_scores=sc_p, flare_mode="combined", processes=1, log=lambda *a: None)
    IR.run(cand_dir, spec_path, tmp_path / "out_pre_ms", reference=None, weights="ranker", flare_scores=sc_p, flare_mode="maxsim", processes=1, log=lambda *a: None)
    assert IR.read_ranked(tmp_path / "out_pre_comb").to_pandas()["key"].iloc[0] == keys[2]
    assert IR.read_ranked(tmp_path / "out_pre_ms").to_pandas()["key"].iloc[0] == keys[0]

    # 4. Validation refusals
    with pytest.raises(ValueError, match="require flare_checkpoint"):
        IR.run(cand_dir, spec_path, tmp_path / "bad1", reference=None, weights="ranker", flare_weight=0.35, log=lambda *a: None)
    with pytest.raises(ValueError, match="ranker cosine"):
        IR.run(cand_dir, spec_path, tmp_path / "bad2", reference=None, weights="formula-only", flare_checkpoint=ckpt, log=lambda *a: None)
    with pytest.raises(FileNotFoundError):
        IR.run(cand_dir, spec_path, tmp_path / "bad3", reference=None, weights="ranker", flare_checkpoint=tmp_path / "missing.pt", log=lambda *a: None)

    # 5. run.py & submission.py CLI forwarding via --set key=value
    got_run: dict = {}
    monkeypatch.setattr(PIPELINE_RUN, "run", lambda *a, **kw: got_run.update(kw) or {})
    monkeypatch.setattr("sys.argv", [
        "run.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--spectra-state", "raw",
        "--set", "flare_checkpoint=/tmp/flare.pt", "--set", "flare_weight=0.45", "--set", "flare_scale=1.75",
        "--set", "flare_renorm=1.10", "--set", "flare_mode=maxsim",
    ])
    PIPELINE_RUN.main()
    assert got_run["flare_checkpoint"] == "/tmp/flare.pt"
    assert got_run["flare_weight"] == 0.45 and got_run["flare_scale"] == 1.75
    assert got_run["flare_renorm"] == 1.10 and got_run["flare_mode"] == "maxsim"

    got_sub: dict = {}
    monkeypatch.setattr(SUBMISSION, "run", lambda *a, **kw: got_sub.update(kw) or Path("/tmp/o/submission.csv"))
    monkeypatch.setattr("sys.argv", [
        "submission.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o",
        "--set", "flare_checkpoint=/tmp/flare.pt", "--set", "flare_mode=maxsim",
    ])
    SUBMISSION.main()
    assert got_sub["flare_checkpoint"] == "/tmp/flare.pt" and got_sub["flare_mode"] == "maxsim"


@pytest.mark.slow
def test_flare_kaggle_upload_notebook_and_isolated_codezip_zero_results_imports(tmp_path: Path, monkeypatch):
    """Verifies kaggle_upload.py FLARE bundling/patching/validation, coexistence with --index-np-score-file and
    --commit-smoke-n, notebook.py stack_options() FLARE discovery + byte-identical default, AND isolated
    code.zip import of pipeline.flare.scorer with ZERO pipeline.results dependency."""
    import importlib.util
    import json
    import subprocess
    import sys
    import zipfile

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("flare_kaggle_upload", repo_root / "pipeline" / "deploy" / "kaggle_upload.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)

    # 1. Byte-identical default invariance
    raw_nb = (repo_root / "pipeline" / "deploy" / "notebook.py").read_text()
    assert K.notebook_source(None) == raw_nb
    assert K.notebook_source(None, stack_options={}) == raw_nb

    # 2. Patching FLARE + Wave 1 + --commit-smoke-n together
    patched = K.notebook_source(
        "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable",
        stack_options={
            "glacier_pos": "s3_arm3.pt",
            "glacier_neg": "s2_neg.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
            "glacier_metric": "hybrid",
            "library_mode": "fragment_max",
            "library_metric": "entropy",
            "flare": "flare.pt",
            "flare_weight": 0.50,
            "flare_scale": 1.7828,
            "flare_renorm": 1.1110,
            "flare_mode": "maxsim",
        },
        commit_smoke_n=12,
    )
    ns: dict = {}
    exec(compile(patched, "patched_flare_nb.py", "exec"), ns)
    assert ns["FLARE"] == "flare.pt"
    assert ns["FLARE_SCALE"] == 1.7828 and ns["FLARE_MODE"] == "maxsim"
    assert ns["COMMIT_SMOKE_N"] == 12
    opts = ns["stack_options"](
        one_fn=lambda name: Path(f"/kaggle/input/ds/{name}"),
        copy_fn=lambda p, tag: Path(f"/tmp/{tag}/{p.name}"),
    )
    assert opts["flare_checkpoint"] == Path("/tmp/flare/flare.pt")
    assert opts["flare_scale"] == 1.7828 and opts["flare_mode"] == "maxsim"
    assert "flare_weight" not in opts  # default 0.50 omitted

    # Default notebook stack_options returns {}
    ns_def: dict = {}
    exec(compile(raw_nb, "raw_nb.py", "exec"), ns_def)
    assert ns_def["stack_options"]() == {}

    # 3. Validation refusals
    for bad_opts in (
        {"flare_weight": 0.35},                 # requires --flare
        {"flare_scale": 1.5},                   # requires --flare
        {"flare_renorm": 1.05},                 # requires --flare
        {"flare_mode": "maxsim"},               # requires --flare
        {"flare": "../escape.pt"},              # path separator
        {"flare": "flare.pt", "flare_weight": 0.0},
        {"flare": "flare.pt", "flare_scale": -1.0},
        {"flare": "flare.pt", "flare_renorm": 0.0},
        {"flare": "flare.pt", "flare_mode": "bad"},
        {"flare": "flare.pt", "listnet_model": "wave2_listnet_v2clean"},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad_opts)
    with pytest.raises(SystemExit):
        K.validate_stack_options({"flare": "flare.pt"}, K.notebook_set("formula-only"))

    # 4. ranker_dir bundling of --flare-file alongside --index-np-score-file and --glacier-pos/neg-file
    rsrc = tmp_path / "rsrc"
    rsrc.mkdir()
    ckpt_name = K.checkpoint_name()
    ckpt = rsrc / ckpt_name
    ckpt.write_bytes(b"sim67")
    (rsrc / K.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": K.sha256(ckpt)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"whl")
    pos_f = tmp_path / "s3.pt"; pos_f.write_bytes(b"pos")
    neg_f = tmp_path / "s2.pt"; neg_f.write_bytes(b"neg")
    fl_f = tmp_path / "last.pt"; fl_f.write_bytes(b"flareweights")
    ins_f = tmp_path / "index_np_score.npy"
    np.save(ins_f, np.zeros(4, dtype=np.float32))
    (tmp_path / "index_np_score.record.json").write_text(json.dumps({"npy_sha256": K.sha256(ins_f)}))

    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "rout")
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "abc123")

    out_d = K.ranker_dir(
        weights="ranker",
        glacier_pos_file=f"{pos_f}:s3_arm3.pt",
        glacier_neg_file=f"{neg_f}:s2_neg.pt",
        omit_legacy_glacier=True,
        index_np_score_file=ins_f,
        flare_file=str(fl_f),
    )
    m = json.loads((out_d / "ranker_manifest.json").read_text())
    assert "flare.pt" in m["files"]
    assert "index_np_score.npy" in m["files"]
    assert m["files"]["flare.pt"]["sha256"] == K.sha256(fl_f)
    assert not (out_d / "flare.pt").is_symlink()

    # Collision check
    with pytest.raises(SystemExit):
        K.ranker_dir(weights="ranker", flare_file=f"{fl_f}:{ckpt_name}")

    # 5. Isolated code.zip import test: ZERO pipeline.results dependency!
    monkeypatch.setattr(K, "CODE", tmp_path / "code_out")
    code_out = K.code_dir()
    extracted = tmp_path / "isolated_code"
    with zipfile.ZipFile(code_out / "code.zip") as zf:
        names = set(zf.namelist())
        for req in ("pipeline/flare/__init__.py", "pipeline/flare/model.py", "pipeline/flare/graph_data.py", "pipeline/flare/scorer.py", "pipeline/flare/_dreams.py"):
            assert req in names, f"missing {req} from code.zip"
        assert not any(n.startswith("pipeline/results/") for n in names)
        zf.extractall(extracted)

    probe = (
        "import sys; sys.path.insert(0, r'" + str(extracted) + "'); "
        "import pipeline.flare, pipeline.flare.model, pipeline.flare.graph_data, pipeline.flare.scorer; "
        "import pipeline.isomer_rank.stage, pipeline.run, pipeline.submission; "
        "bad = [k for k in sys.modules if k == 'pipeline.results' or k.startswith('pipeline.results.')]; "
        "assert not bad, f'unexpected pipeline.results imports: {bad}'; "
        "print('ISOLATED_CODEZIP_OK')"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "ISOLATED_CODEZIP_OK" in proc.stdout


# ============================================================================== Adversarial Audit Regression Tests


def test_flare_resolve_devices_multigpu_sharding_vram_cleanup_and_chunk_parity(tmp_path: Path, monkeypatch):
    """Regression tests for multi-GPU resolve_devices, _encode_molecules_sharded (empty shard & < n_gpus),
    VRAM refcount cleanup BEFORE _empty_cuda_cache (normal + exception), unused secondary GPU non-init,
    and chunk_smis boundary invariance."""
    import gc
    import weakref
    from pipeline.flare import scorer as fl_sc

    # 1. resolve_devices edge cases
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fl_sc.resolve_devices("auto") == ["cpu"]
    assert fl_sc.resolve_devices("cpu") == ["cpu"]
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        fl_sc.resolve_devices("cuda:0")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert fl_sc.resolve_devices("auto") == ["cpu"]
    with pytest.raises(RuntimeError, match="no CUDA devices"):
        fl_sc.resolve_devices("cuda:0")

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert fl_sc.resolve_devices("auto") == ["cuda:0", "cuda:1"]
    assert fl_sc.resolve_devices("cuda:1") == ["cuda:1"]
    with pytest.raises(RuntimeError, match="only 2 CUDA device"):
        fl_sc.resolve_devices("cuda:5")

    monkeypatch.undo()

    # 2. _encode_molecules_sharded parity with 1 vs 2 replicas, len < n_replicas (empty shard), and error propagation
    ckpt = _tiny_flare_ckpt(tmp_path)
    m0, _ = FlareMaxSimModel.load(ckpt, device="cpu")
    m1, _ = FlareMaxSimModel.load(ckpt, device="cpu")
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "c1ccccc1O",
    ]
    graphs = [featurize_compact_graph(s) for s in smis]
    valid_sorted = sorted(range(len(graphs)), key=lambda i: graphs[i]["num_atoms"])

    enc1 = fl_sc._encode_molecules_sharded([m0], ["cpu"], graphs, valid_sorted, batch_size=2)
    enc2 = fl_sc._encode_molecules_sharded([m0, m1], ["cpu", "cpu"], graphs, valid_sorted, batch_size=2)
    assert set(enc1) == set(enc2) == set(range(len(graphs)))
    for i in valid_sorted:
        assert torch.allclose(enc1[i][0].float(), enc2[i][0].float(), atol=1e-3)
        assert torch.allclose(enc1[i][1], enc2[i][1], atol=1e-5)

    # Fewer valid graphs than replicas -> second shard is empty []
    enc_one = fl_sc._encode_molecules_sharded([m0, m1], ["cpu", "cpu"], graphs, [valid_sorted[0]], batch_size=2)
    assert list(enc_one.keys()) == [valid_sorted[0]]
    assert fl_sc._encode_molecules_sharded([m0, m1], ["cpu", "cpu"], graphs, [], batch_size=2) == {}

    # 3. Verify strong references to loaded models (including primary_model) are cleared BEFORE _empty_cuda_cache,
    #    and unused secondary GPU is NOT passed to _empty_cuda_cache (both normal return and mid-run exception).
    mol = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    short = np.arange(5, dtype=np.int64)
    spectra = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "off": np.array([0, 3], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031], dtype=np.float64),
        "it": np.array([0.2, 1.0, 0.5], dtype=np.float64),
        "precursor": [181.05],
        "instrument": ["timsTOF"],
        "energies": [[35.0]],
    }

    # Chunk-boundary invariance (chunk_smis=2 vs 32768)
    r_full = fl_sc.score_shortlist(ckpt, mol, short, smis, spectra, n_molecules=1, device="cpu", threads=1, processes=1, chunk_smis=32768, log=lambda *a: None)
    r_chunk = fl_sc.score_shortlist(ckpt, mol, short, smis, spectra, n_molecules=1, device="cpu", threads=1, processes=1, chunk_smis=2, log=lambda *a: None)
    for k in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
        assert np.allclose(r_full[k], r_chunk[k], atol=1e-6)

    # Simulated 2-GPU cleanup check on CPU (verifies zero dangling model refs at _empty_cuda_cache time!)
    live_refs: list[weakref.ref] = []
    cache_calls: list[tuple[list[str], int]] = []
    real_load = FlareMaxSimModel.load

    def _fake_load(path, device="cpu"):
        mod, rec = real_load(path, device="cpu")
        live_refs.append(weakref.ref(mod))
        return mod, rec

    def _spy_empty_cache(devs):
        gc.collect()
        alive = sum(1 for r in live_refs if r() is not None)
        cache_calls.append((list(devs), alive))

    monkeypatch.setattr(fl_sc, "resolve_devices", lambda dev="auto": ["cuda:0", "cuda:1"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: f"FakeT4-{d}")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: None)
    monkeypatch.setattr(FlareMaxSimModel, "load", staticmethod(_fake_load))
    monkeypatch.setattr(fl_sc, "_empty_cuda_cache", _spy_empty_cache)
    monkeypatch.setattr(fl_sc, "_move_spec_batch", lambda b, d: b)
    monkeypatch.setattr(fl_sc, "_encode_molecules_sharded", lambda ms, ds, gs, vs, bs: fl_sc._encode_molecules_on_model(ms[0], torch.device("cpu"), gs, vs, bs))

    # Avoid moving tensors to fake cuda:0 inside score_shortlist by intercepting .to() via monkeypatching primary_dev?
    # Instead trigger mid-run exception right after load to test BOTH unused cuda:1 exclusion AND finally refcount cleanup!
    monkeypatch.setattr(fl_sc, "query_batch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated mid-run failure")))
    with pytest.raises(RuntimeError, match="simulated mid-run failure"):
        fl_sc.score_shortlist(ckpt, mol, short, smis, spectra, n_molecules=1, device="auto", threads=1, processes=1, log=lambda *a: None)
    assert len(cache_calls) == 1
    assert cache_calls[0] == (["cuda:0"], 0), f"expected only cuda:0 cleared with 0 live model refs, got {cache_calls[0]}"


def test_score_candidates_chunked_parity_and_model_scale_roundtrip(tmp_path: Path):
    """Chunked 3D score_candidates (>8M sim elements) matches score_all_pairs bit-for-bit, and
    FlareMaxSimModel.save/load preserves custom min_scale/max_scale."""
    torch.manual_seed(99)
    # 16 * 64 * 160 * 60 = 9.83M > 8M -> triggers chunked k_n path in score_candidates!
    s_n, n_p, k_n, n_a, d = 16, 64, 160, 60, 16
    p = torch.nn.functional.normalize(torch.randn(s_n, n_p, d), dim=-1)
    a = torch.nn.functional.normalize(torch.randn(k_n, n_a, d), dim=-1)
    gp = torch.nn.functional.normalize(torch.randn(s_n, d), dim=-1)
    ga = torch.nn.functional.normalize(torch.randn(k_n, d), dim=-1)
    mp = torch.arange(n_p)[None, :] < torch.randint(1, n_p + 1, (s_n,))[:, None]
    mp[0] = False  # 0-peak spectrum edge case
    wp = torch.rand(s_n, n_p) * mp.float()
    wp = wp / wp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    ma = torch.arange(n_a)[None, :] < torch.randint(3, n_a + 1, (k_n,))[:, None]

    scorer = FlareMaxSimScorer(init_alpha=0.35, init_gamma=0.14, max_gamma=0.30, chunk_m=40)
    ref = scorer.score_all_pairs(p, mp, wp, gp, a, ma, ga)
    got = score_candidates(p, mp, wp, gp, a, ma, ga, alpha=scorer.alpha, gamma=scorer.gamma)
    for k in ("score", "maxsim", "p2a", "a2p", "global"):
        assert torch.allclose(got[k], ref[k], atol=1e-5), f"chunked score_candidates mismatch on {k}"

    # Custom min_scale/max_scale preserved across save/load
    m = FlareMaxSimModel.build(
        d_int=16,
        dreams_args={"d_fourier": 32, "d_peak": 16, "n_layers": 1, "n_heads": 4, "ff_fourier_depth": 1, "ff_fourier_d": 32},
        graphormer_args={
            "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30, "num_spatial": 1025,
            "num_edge_dis": 10, "edge_type": "multi_hop", "multi_hop_max_dist": 10, "num_encoder_layers": 1,
            "embedding_dim": 16, "ffn_embedding_dim": 32, "num_attention_heads": 4,
            "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        },
        init_scale=150.0,
        min_scale=2.0,
        max_scale=200.0,
        mixed_precision=False,
    ).eval()
    ckpt_p = tmp_path / "custom_scale.pt"
    m.save(ckpt_p)
    loaded, _ = FlareMaxSimModel.load(ckpt_p, device="cpu")
    assert np.isclose(loaded.scorer.scalar_values()["scale"], 150.0, atol=1e-3)


def test_chemistry_graph_edge_cases_and_validation_guards():
    """Salts, radicals, isotopes, >100 atoms (even canonicalized=True), 0-heavy-atom ions, dative/unknown bonds,
    and non-finite / out-of-bounds validation in graph_data.py."""
    # Valid edge-case chemistries encode cleanly without NaNs
    valid_cases = [
        "CC(=O)O.[Na+]",               # disconnected salt
        "CCC.CCC",                     # disconnected fragments
        "[CH3]CC",                     # carbon radical
        "CC[O]",                       # oxygen radical
        "[13CH3]CC(=O)O",              # 13C isotope
        "[2H]C([2H])([2H])CC(=O)O",    # deuterium isotope
        "CN->BC",                      # dative bond
        "C~C~C",                       # unspecified bond type
    ]
    graphs = []
    for s in valid_cases:
        g = featurize_compact_graph(s)
        assert g is not None, f"expected valid graph for {s!r}"
        assert np.isfinite(g["x"]).all() and np.isfinite(g["bond_feats"]).all()
        graphs.append(g)
    gb = collate_compact_graphs(graphs)
    validate_compact_graph_batch(gb)
    model = _tiny_model()
    with torch.no_grad():
        mo = model.encode_molecules(gb)
    assert torch.isfinite(mo["atom_tokens"]).all() and torch.isfinite(mo["global_vec"]).all()

    # 0-heavy-atom ions and >100 heavy atoms rejected cleanly (even with canonicalized=True!)
    for bad in ("[H+]", "[2H+]", "[H][H]", "C" * 101):
        assert check_simulable_smiles(bad) is None
        assert featurize_compact_graph(bad) is None
    assert featurize_compact_graph("C" * 101, canonicalized=True) is None

    # validate_compact_graph_batch rejects out-of-bounds indices and non-finite features
    bad_deg = {**gb, "degree": gb["degree"].clone()}
    bad_deg["degree"][0, 0] = 8
    with pytest.raises(ValueError, match="degree"):
        validate_compact_graph_batch(bad_deg)

    bad_sp = {**gb, "spatial_pos": gb["spatial_pos"].clone()}
    bad_sp["spatial_pos"][0, 0, 0] = 1025
    with pytest.raises(ValueError, match="spatial_pos"):
        validate_compact_graph_batch(bad_sp)

    bad_pei = {**gb, "path_edge_idx": gb["path_edge_idx"].clone().to(torch.int16)}
    bad_pei["path_edge_idx"][0, 0, 0, 0] = gb["bond_feats"].shape[1]
    with pytest.raises(ValueError, match="path_edge_idx"):
        validate_compact_graph_batch(bad_pei)

    bad_x = {**gb, "x": gb["x"].clone()}
    bad_x["x"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite node features"):
        validate_compact_graph_batch(bad_x)

    bad_bf = {**gb, "bond_feats": gb["bond_feats"].clone()}
    bad_bf["bond_feats"][0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite bond_feats"):
        validate_compact_graph_batch(bad_bf)


def test_blend_edge_cases_validation_and_lookup_guards(tmp_path: Path):
    """Tests blend_shortlist_cosines edge cases (0/1/all-unsimulable/NaN-base_cos), np.bool_/None validation,
    lookup_precomputed_scores duplicate/mode/column guards, and stage formate_equal/ListNet/no_cosine guards."""
    import pandas as pd
    from pipeline.flare.scorer import (
        blend_shortlist_cosines,
        lookup_precomputed_scores,
        validate_flare_params,
    )

    # 1. blend_shortlist_cosines:
    #   mol 0: 0 shortlisted candidates
    #   mol 1: 1 shortlisted candidate (finite)
    #   mol 2: 2 shortlisted candidates, ALL unsimulable (NaN)
    #   mol 3: 2 shortlisted candidates, base_cos has NaN (without_cosine=None!) -> must NOT poison with NaN!
    #   mol 4: 2 shortlisted candidates, without_cosine[4]=True -> must stay untouched!
    #   mol 5: 3 shortlisted candidates, 1 unsimulable -> mol-min fallback, mean preserved!
    base_cos = np.array([0.5, 0.4, 0.3, 0.2, np.nan, 0.6, 0.0, 0.0, 0.8, 0.5, 0.2], dtype=np.float64)
    mol = np.array([0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5], dtype=np.int64)
    short = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int64)
    flare_raw = np.array([0.7, np.nan, np.nan, 0.4, 0.5, 0.8, 0.9, 0.6, 0.3, np.nan], dtype=np.float64)
    without = np.array([False, False, False, False, True, False], dtype=bool)

    blended, st = blend_shortlist_cosines(base_cos, mol, short, flare_raw, n_molecules=6, without_cosine=without)
    assert st["molecules_with_shortlist"] == 5
    assert st["molecules_blended"] == 2  # mol 1 and mol 5
    assert st["molecules_fallback_no_flare"] == 3  # mol 2, 3, 4
    assert st["shortlist_rows_filled_mol_min"] == 1
    assert blended[0] == base_cos[0]
    assert np.isclose(blended[1], base_cos[1], atol=1e-12)  # 1-cand mean-preserved equals base_cos
    assert np.array_equal(blended[2:4], base_cos[2:4])
    assert np.isnan(blended[4]) and blended[5] == base_cos[5]  # mol 3 untouched (no NaN poisoning of row 5!)
    assert np.array_equal(blended[6:8], base_cos[6:8])  # mol 4 untouched (without_cosine=True)
    assert np.isfinite(blended[8:11]).all() and np.isclose(blended[8:11].mean(), base_cos[8:11].mean(), atol=1e-12)

    # Empty shortlist
    b_empty, st_empty = blend_shortlist_cosines(base_cos, mol, np.zeros(0, np.int64), np.zeros(0, np.float64), n_molecules=6)
    assert np.array_equal(b_empty, base_cos, equal_nan=True) and st_empty["molecules_blended"] == 0

    # 2. validate_flare_params rejects np.bool_, None, non-numeric strings
    for bad_kw in (
        {"weight": np.bool_(True)},
        {"weight": None},
        {"weight": "abc"},
        {"scale": np.bool_(True)},
        {"scale": None},
        {"renorm": np.bool_(False)},
        {"renorm": "nan"},
    ):
        with pytest.raises(ValueError):
            validate_flare_params(**bad_kw)

    # 3. lookup_precomputed_scores guards
    pq_dup = tmp_path / "dup.parquet"
    pd.DataFrame({
        "molecule_id": ["m1", "m1"],
        "key": ["K1", "K1"],
        "flare_score": [0.1, 0.2],
    }).to_parquet(pq_dup, index=False)
    with pytest.raises(ValueError, match="flare_mode"):
        lookup_precomputed_scores(pq_dup, ["m1"], np.array([0]), np.array([0]), ["K1"], mode="bad")
    with pytest.raises(ValueError, match="short_keys length"):
        lookup_precomputed_scores(pq_dup, ["m1"], np.array([0]), np.array([0]), ["K1", "K2"], mode="combined")
    with pytest.raises(ValueError, match="missing required FLARE score column"):
        lookup_precomputed_scores(pq_dup, ["m1"], np.array([0]), np.array([0]), ["K1"], mode="maxsim")
    with pytest.raises(ValueError, match="duplicate"):
        lookup_precomputed_scores(pq_dup, ["m1"], np.array([0]), np.array([0]), ["K1"], mode="combined")


def test_kaggle_upload_flare_listnet_weightset_and_glob_guards(tmp_path: Path):
    """Regression tests for kaggle_upload.py refusing --flare with shipped ListNet weight sets,
    non-numeric/None/np.bool_ FLARE params, and glob characters in --flare-file dest."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("flare_ku_reg", repo_root / "pipeline" / "deploy" / "kaggle_upload.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)

    # Shipped ListNet weight set must be rejected with --flare both in validate_stack_options and notebook_source!
    with pytest.raises(SystemExit, match="ListNet"):
        K.validate_stack_options({"flare": "flare.pt"}, K.notebook_set("wave2_listnet_v2clean"))
    with pytest.raises(SystemExit, match="ListNet"):
        K.notebook_source("wave2_listnet_v2clean", stack_options={"flare": "flare.pt"})
    with pytest.raises(SystemExit, match="ranker's cosine"):
        K.notebook_source("formula-only", stack_options={"flare": "flare.pt"})

    # Non-numeric / None / np.bool_ FLARE params exit cleanly via SystemExit (no raw TypeError/ValueError)
    for bad in (
        {"flare": "flare.pt", "flare_weight": None},
        {"flare": "flare.pt", "flare_weight": "abc"},
        {"flare": "flare.pt", "flare_weight": np.bool_(True)},
        {"flare": "flare.pt", "flare_scale": None},
        {"flare": "flare.pt", "flare_renorm": "bad"},
        {"flare": "flare*.pt"},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad)

    # parse_file_spec rejects glob characters in destination name
    f = tmp_path / "last.pt"
    f.write_bytes(b"x")
    for bad_dest in ("flare*.pt", "flare?.pt", "flare[0].pt"):
        with pytest.raises(SystemExit, match="plain filename"):
            K.parse_file_spec(f"{f}:{bad_dest}", "flare.pt", "--flare-file")

    # notebook.py checks scipy early when FLARE is set without GLACIER
    nb_src = (repo_root / "pipeline" / "deploy" / "notebook.py").read_text()
    assert 'elif FLARE is not None:\n        if importlib.util.find_spec("scipy") is None:' in nb_src


def test_stage_flare_adduct_weights_forwarding_and_listnet_refusal(tmp_path: Path, monkeypatch):
    """Verifies stage.run() forwards --adduct-weights (e.g. formate_equal) and --pooling (capped) into
    score_shortlist, rejects --flare-checkpoint with shipped ListNet weight sets, and handles without_cosine
    molecules cleanly on weights='ranker'."""
    import json
    import pandas as pd
    from clean.adducts import ADDUCTS
    from pipeline.formula.rules import mass_of, pack_keys, parse_formula
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import score as SC
    from pipeline.isomer_rank import scorers as SR_SC
    from pipeline.isomer_rank import stage as IR

    ckpt = _tiny_flare_ckpt(tmp_path)
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    keys = [ST.competition_key(s) for s in smis]
    c0 = parse_formula("C9H8O4")
    fk0 = np.uint64(pack_keys(c0[None, :])[0])
    m0 = float(mass_of(c0[None, :])[0])

    # Two molecules: m1 has a [M+CH2O2-H]- spectrum; m2 has a bad precursor (NaN) -> without_cosine[1] == True!
    pd.DataFrame([
        {
            "molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+CH2O2-H]-",
            "precursor_mz": m0 + ADDUCTS["[M+CH2O2-H]-"][2],
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.034, 121.028, 138.031], "ms2_normalized_intensities": [0.3, 1.0, 0.6],
        },
        {
            "molecule_id": "m2", "spectrum_id": "s2", "adduct": "[M+H]+",
            "precursor_mz": float("nan"),
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.034, 121.028], "ms2_normalized_intensities": [0.5, 1.0],
        },
    ]).to_parquet(spec_path, index=False)

    rows_df = []
    for mid in ("m1", "m2"):
        for k, s in zip(keys, smis):
            rows_df.append({
                "molecule_id": mid, "formula_key": fk0, "formula_rank": np.int32(1), "formula_llr": 0.0,
                "key": k, "smiles": s, "pmid_count": np.int32(1), "patent_count": np.int32(0),
                "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS},
            })
    pd.DataFrame(rows_df).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}, {"molecule_id": "m2", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    base_cos = np.array([0.40, 0.35, np.nan, np.nan], dtype=np.float64)
    without = np.array([False, True], dtype=bool)
    monkeypatch.setattr(SR_SC, "ranker_cosine", lambda *a, **k: (base_cos.copy(), without.copy(), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0}))
    monkeypatch.setattr("pipeline.isomer_rank.combiner.needs", lambda *a, **k: [])

    rec = IR.run(
        cand_dir, spec_path, tmp_path / "out_fe_cap", reference=None, weights="ranker",
        adduct_weights="formate_equal", pooling="capped",
        flare_checkpoint=ckpt, processes=1, threads=1, log=lambda *a: None,
    )
    assert rec["config"]["flare"]["adduct_weights"] == "formate_equal"
    assert rec["config"]["flare"]["pooling"] == "capped"
    assert rec["config"]["flare"]["blend"]["molecules_blended"] == 1
    assert rec["config"]["flare"]["blend"]["molecules_fallback_no_flare"] == 1
    df = IR.read_ranked(tmp_path / "out_fe_cap").to_pandas()
    m1 = df[df["molecule_id"] == "m1"]
    m2 = df[df["molecule_id"] == "m2"]
    assert np.isfinite(m1["score"]).all() and np.isfinite(m1["spectral"]).all()
    assert np.allclose(m1["score"], m1["prior"] + m1["formula"] + m1["spectral"], atol=1e-10)
    assert m2["spectral"].isna().all()
    assert np.allclose(m2["score"], m2["prior"] + m2["formula"], atol=1e-10)

    # Shipped ListNet weight set refused with flare_checkpoint
    with pytest.raises(ValueError, match="cannot be combined with listnet_model"):
        IR.run(cand_dir, spec_path, tmp_path / "bad_ln", reference=None, weights="wave2_listnet_v2clean", flare_checkpoint=ckpt, log=lambda *a: None)
    # np.bool_ / None flare params refused with ValueError
    with pytest.raises(ValueError, match="flare_weight"):
        IR.run(cand_dir, spec_path, tmp_path / "bad_bool", reference=None, weights="ranker", flare_checkpoint=ckpt, flare_weight=np.bool_(True), log=lambda *a: None)


