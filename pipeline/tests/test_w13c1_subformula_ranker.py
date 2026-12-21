"""Comprehensive Stage-0 test suite for W13-C1 (`exp-w13c-subformula-ranker-fp`).

Verifies:
  1. Subformula tokenizer `M2` (`max(15 ppm, 2 mDa)`, `top_k=4`, all 10 adducts, 10 elements,
     tier + ppm ranking, `(C, H, O, N, P, S, F, Cl, Br, I, RDBE, ppm, log_i, rel_i, assigned)`).
  2. Continuous Fourier `m/z` residual embedding (non-zero & mass-sensitive on unassigned peaks).
  3. Strict `-inf` attention padding mask invariant (zero weight on padded keys, padded-key
     perturbation invariance, zero NaN gradients, `attention_mask_mode="key"`).
  4. `PG-02` `15–25%` stochastic subformula-token dropout on `sim_spectra` (zeroes subformula
     vector + `assigned_flag=0`, preserves continuous `m/z` & intensities).
  5. `PG-01` `sim_augment` determinism and rank-order preservation.
  6. `5,286`-bit Head-1 ordering (`[Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3]`, stereo-stripped,
     `[:4096]` clean `W13-B` slice).
  7. Gradient flow on ALL conditioning (`adduct`, `energy`, `polarity`, `stepped`) and architecture
     modules + locked `use_instrument_token=False` and `strip_stereo=False`.
  8. 2-step CPU training smoke test passing `pipeline/model_health.py` + strict `weights_only=True`
     checkpoint reload + `resume_state.pt` generation.
  9. `>100`-atom unsimulable SMILES filter (`filter_simulable_smiles`).
 10. Isolated-tarball `python3 -I -m pipeline.subformula_ranker.train --help` CLI test.
 11. Mocked non-dry-run `ColabSession` signature test for `colab_train_w13c1.py` (+5 min margin,
     `model_health.py` bundled, exact bound-method calls, A100 vs L4 micro-batch adaptation).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import numpy as np
import pytest
import torch

from pipeline import model_health
from pipeline.paths import ROOT
from pipeline.subformula_ranker.data import (
    collate_w13c1_batch,
    filter_simulable_smiles,
    flatten_arrow_list_column,
    load_banned_ik14_file,
    make_synthetic_smoke_samples,
)
from pipeline.subformula_ranker.fp_targets import (
    FP_TOTAL_BITS,
    MACCS_BITS,
    MORGAN_R2_BITS,
    MORGAN_R3_BITS,
    combine_pack_4262_with_r3,
    compute_fp_5286,
    pack_bits_5286,
    unpack_bits_5286,
)
from pipeline.subformula_ranker.model import (
    ContinuousFourierMzEncoder,
    FingerprintHead,
    SubformulaRankerConfig,
    SubformulaRankerModel,
)
from pipeline.subformula_ranker.sim_augment import (
    RealTemplateBank,
    SimAugmentConfig,
    augment_sim_with_real_template,
)
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_LIST,
    CAND_FEAT_DIM,
    N_ELEMENTS,
    PROTON,
    TokenizerConfig,
    apply_sim_subformula_dropout,
    tokenize_spectrum,
)
from pipeline.subformula_ranker.train import build_argparser as build_train_argparser
from pipeline.subformula_ranker.train import train_w13c1

pytestmark = pytest.mark.slow

COLAB_LAUNCHER_PATH = (
    ROOT / "pipeline" / "results" / "track3_w13c_subformula_ranker" / "colab_train_w13c1.py"
)


def _load_colab_launcher():
    spec = importlib.util.spec_from_file_location("_test_w13c1_colab_launcher", COLAB_LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. Tokenizer & PG-02 dropout


def test_tokenizer_m2_all_10_adducts_and_feature_layout() -> None:
    """Verify M2 subformula assignment, top_k=4, 15-d feature layout, and all 10 adducts."""
    cfg = TokenizerConfig(grammar="M2", ppm=15.0, mz_floor_da=0.002, top_k=4, max_peaks=16)
    # Aspirin C9H8O4: exact [C7H5O3]+ (salicyloyl fragment) = 7*12 + 4*1.00782503207 + 3*15.99491461957 + PROTON
    frag_mz = 7 * 12.0 + 4 * 1.00782503207 + 3 * 15.99491461957 + PROTON  # ~121.0284
    unassigned_mz = 113.7777  # impossible subformula for C9H8O4
    tok = tokenize_spectrum(
        mz=[unassigned_mz, frag_mz],
        inten=[0.4, 1.0],
        precursor_mz=181.0495,
        formula_str="C9H8O4",
        adduct="[M+H]+",
        cfg=cfg,
    )
    assert tok["cand_counts"].shape == (16, 4, N_ELEMENTS)
    assert tok["cand_feats"].shape == (16, 4, CAND_FEAT_DIM)
    assert tok["cand_valid"].shape == (16, 4)
    assert int(tok["num_peaks"]) == 2
    # Peaks sorted ascending: idx 0 is unassigned_mz, idx 1 is frag_mz
    assert tok["assigned_flag"][0] == 0.0
    assert not tok["cand_valid"][0].any()
    assert tok["assigned_flag"][1] == 1.0
    assert tok["cand_valid"][1, 0]
    # Check exact (C, H, O, N, ...) order in cand_counts[1, 0] -> C=7, H=5, O=3
    c0 = tok["cand_counts"][1, 0]
    assert (c0[0], c0[1], c0[2], c0[3]) == (7.0, 5.0, 3.0, 0.0)
    assert tok["cand_feats"][1, 0, 14] == 1.0  # assigned_flag
    assert abs(float(tok["cand_feats"][1, 0, 11])) < 1.0  # ppm error near 0

    # Smoke all 10 adducts with a valid parent formula
    for add in ADDUCT_LIST:
        t = tokenize_spectrum([100.05, 150.08], [0.5, 1.0], 220.1, "C12H16N2O3", add, cfg=cfg)
        assert t["peak_mask"][:2].all()
        assert not t["peak_mask"][2:].any()


def test_pg02_sim_subformula_dropout_preserves_continuous_mz() -> None:
    """Verify 20% sim subformula dropout zeros subformulas + sets assigned=0 while keeping m/z & intensities."""
    cfg = TokenizerConfig(max_peaks=32, top_k=4)
    # Build 20 exact [CnH2n+1]+ style fragments from C20H42O2
    mzs = [12.0 * k + (2 * k) * 1.00782503207 + PROTON for k in range(3, 20)]
    intens = [0.1 + 0.05 * i for i in range(len(mzs))]
    tok = tokenize_spectrum(mzs, intens, 315.3258, "C20H42O2", "[M+H]+", cfg=cfg)
    n_asgn_before = int((tok["assigned_flag"] > 0.5).sum())
    assert n_asgn_before >= 15

    # Run 50 trials at drop_prob=0.20 and verify empirical rate in [0.12, 0.28] and exact m/z preservation
    rng = np.random.default_rng(12345)
    total_before = 0
    total_dropped = 0
    for _ in range(50):
        dropped = apply_sim_subformula_dropout(tok, drop_prob=0.20, rng=rng, inplace=False)
        np.testing.assert_array_equal(dropped["peak_mz"], tok["peak_mz"])
        np.testing.assert_array_equal(dropped["peak_nl_mz"], tok["peak_nl_mz"])
        np.testing.assert_array_equal(dropped["peak_rel_inten"], tok["peak_rel_inten"])
        np.testing.assert_array_equal(dropped["peak_log_inten"], tok["peak_log_inten"])
        np.testing.assert_array_equal(dropped["peak_mask"], tok["peak_mask"])
        unassigned_now = (tok["assigned_flag"] > 0.5) & (dropped["assigned_flag"] < 0.5)
        if unassigned_now.any():
            assert float(np.abs(dropped["cand_counts"][unassigned_now]).max()) == 0.0
            assert float(np.abs(dropped["cand_feats"][unassigned_now]).max()) == 0.0
            assert not dropped["cand_valid"][unassigned_now].any()
        total_before += n_asgn_before
        total_dropped += int(unassigned_now.sum())

    emp_rate = total_dropped / float(total_before)
    assert 0.14 <= emp_rate <= 0.26, f"Expected empirical dropout ~0.20, got {emp_rate:.4f}"


def test_pg01_sim_augment_determinism() -> None:
    """Verify PG-01 sim_augment is deterministic and produces valid base-peak-normalized spectra."""
    bank = RealTemplateBank.default_fallback(seed=7, n=8)
    tpl = bank.templates[0]
    mz = np.linspace(55.0, 290.0, 80, dtype=np.float32)
    inten = np.linspace(0.0002, 1.0, 80, dtype=np.float32)
    cfg = SimAugmentConfig()
    m1, i1, ce1, s1 = augment_sim_with_real_template(mz, inten, 300.1, 40.0, True, tpl, np.random.default_rng(99), cfg)
    m2, i2, ce2, s2 = augment_sim_with_real_template(mz, inten, 300.1, 40.0, True, tpl, np.random.default_rng(99), cfg)
    np.testing.assert_array_equal(m1, m2)
    np.testing.assert_array_equal(i1, i2)
    assert ce1 == ce2 and s1 == s2
    assert len(m1) > 0 and np.all(np.diff(m1) >= 0)
    assert abs(float(i1.max()) - 1.0) < 1e-5


# --------------------------------------------------------------------------- 2. Continuous Fourier m/z & 5286-bit FP


def test_continuous_fourier_mz_residual_on_unassigned_peaks() -> None:
    """Verify continuous Fourier m/z residual produces distinct non-zero embeddings for unassigned peaks."""
    enc = ContinuousFourierMzEncoder(d_model=64, dropout=0.0)
    enc.eval()
    mz = torch.tensor([[123.4567, 234.5678]], dtype=torch.float32)
    nl = torch.tensor([[176.5433, 65.4322]], dtype=torch.float32)
    li = torch.tensor([[-1.0, -1.0]], dtype=torch.float32)
    ri = torch.tensor([[0.3679, 0.3679]], dtype=torch.float32)
    out = enc(mz, nl, li, ri)
    assert out.shape == (1, 2, 64)
    assert torch.isfinite(out).all()
    assert float(out[0, 0].detach().norm()) > 0.1
    assert float((out[0, 0] - out[0, 1]).detach().norm()) > 0.1


def test_fp_5286_strict_ordering_and_stereo_invariance() -> None:
    """Verify [Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3] ordering, stereo-stripping, and pack round-trip."""
    smi_r = "C[C@H](O)c1ccccc1"
    smi_s = "C[C@@H](O)c1ccccc1"
    fp_r = compute_fp_5286(smi_r)
    fp_s = compute_fp_5286(smi_s)
    assert fp_r.shape == (FP_TOTAL_BITS,) == (5286,)
    assert MORGAN_R2_BITS == 4096 and MACCS_BITS == 166 and MORGAN_R3_BITS == 1024
    # Stereo-stripped invariance
    np.testing.assert_array_equal(fp_r, fp_s)
    # Non-trivial active bits in every segment
    assert int(fp_r[:4096].sum()) > 0
    assert int(fp_r[4096:4262].sum()) > 0
    assert int(fp_r[4262:5286].sum()) > 0
    # Pack/unpack round-trip
    packed = pack_bits_5286(fp_r)
    unpacked = unpack_bits_5286(packed)
    np.testing.assert_array_equal(fp_r, unpacked)
    # combine_pack_4262_with_r3 must match compute_fp_5286 bit-for-bit (bitorder='big' matching w13_unified_timstof_pack!)
    m4096_packed = np.packbits(fp_r[:4096], bitorder="big")
    maccs_packed = np.packbits(fp_r[4096:4262], bitorder="big")
    combined_from_smi = combine_pack_4262_with_r3(m4096_packed, maccs_packed, smi_r)
    np.testing.assert_array_equal(combined_from_smi, fp_r)

    # If real w13_unified_timstof_pack is mounted, assert 0 bit diffs on real packed rows
    from pipeline.paths import INPUTS

    pack_dir = INPUTS / "w13_unified_timstof_pack"
    if (pack_dir / "morgan4096_packed.npy").is_file() and (pack_dir / "molecules.parquet").is_file():
        import pyarrow.parquet as pq

        pmols = pq.read_table(pack_dir / "molecules.parquet", columns=["smiles"]).to_pandas().head(5)
        m_p = np.load(pack_dir / "morgan4096_packed.npy", mmap_mode="r")
        mc_p = np.load(pack_dir / "maccs166_packed.npy", mmap_mode="r")
        for idx_r, smi_p in enumerate(pmols["smiles"]):
            expected = compute_fp_5286(str(smi_p))
            actual = combine_pack_4262_with_r3(m_p[idx_r], mc_p[idx_r], str(smi_p))
            assert int((expected != actual).sum()) == 0, f"Bit mismatch on real pack row {idx_r}"
    # Clean [:4096] slice helper for W13-B
    logits = torch.randn(2, FP_TOTAL_BITS)
    assert FingerprintHead.slice_morgan4096(logits).shape == (2, 4096)


# --------------------------------------------------------------------------- 3. -inf mask & gradient flow


def test_strict_neg_inf_attention_mask_and_invariants() -> None:
    """Verify padded keys receive strictly 0 attention weight and perturbing padded peaks does not change outputs."""
    cfg = SubformulaRankerConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128, dropout=0.0, d_int=32, fp_hidden=64
    )
    assert cfg.use_instrument_token is False
    assert cfg.strip_stereo is False
    assert cfg.attention_mask_mode == "key"

    with pytest.raises(ValueError, match="use_instrument_token=False"):
        SubformulaRankerConfig(use_instrument_token=True)
    with pytest.raises(ValueError, match="strip_stereo=False"):
        SubformulaRankerConfig(strip_stereo=True)
    with pytest.raises(ValueError, match="attention_mask_mode='key'"):
        SubformulaRankerConfig(attention_mask_mode="legacy_query")

    gargs = {"num_encoder_layers": 1, "embedding_dim": 64, "ffn_embedding_dim": 128, "num_attention_heads": 4}
    model = SubformulaRankerModel(cfg=cfg, graphormer_args=gargs, tokenizer_cfg=TokenizerConfig(max_peaks=16))
    model.eval()

    samples = make_synthetic_smoke_samples(n_samples=2, tok_cfg=TokenizerConfig(max_peaks=16))
    batch = collate_w13c1_batch(samples)
    sb = batch["spec_batch"]
    # Confirm there are padded peak slots
    assert (~sb["peak_mask"]).any()

    out1 = model.encode_spectra(sb, return_attn_weights=True)
    attn = out1["last_attn_weights"]  # (B, H, 1+N_p, 1+N_p)
    assert torch.isfinite(attn).all()
    valid_key = torch.cat([torch.ones((2, 1), dtype=torch.bool), sb["peak_mask"]], dim=1)
    # Strictly zero attention probability on every padded key (proves -inf mask, NOT 0/1 mask)
    padded_weights = attn.masked_select(~valid_key[:, None, None, :])
    assert float(padded_weights.detach().abs().max()) == 0.0

    # Perturb padded peak slots arbitrarily -> outputs on valid tokens & FP logits must be bit-identical
    sb_pert = {k: v.clone() for k, v in sb.items()}
    pad_mask = ~sb_pert["peak_mask"]
    sb_pert["peak_mz"][pad_mask] = 999.9
    sb_pert["peak_nl_mz"][pad_mask] = -555.5
    sb_pert["cand_feats"][pad_mask] = 42.0
    out2 = model.encode_spectra(sb_pert)
    torch.testing.assert_close(out1["fp_logits"], out2["fp_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1["global_vec"], out2["global_vec"], atol=1e-5, rtol=1e-5)


def test_gradient_flow_all_conditioning_and_architecture_modules() -> None:
    """Verify non-zero finite gradients flow into EVERY conditioning table and architecture module."""
    cfg = SubformulaRankerConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128, dropout=0.0, d_int=32, fp_hidden=64
    )
    gargs = {"num_encoder_layers": 1, "embedding_dim": 64, "ffn_embedding_dim": 128, "num_attention_heads": 4}
    model = SubformulaRankerModel(cfg=cfg, graphormer_args=gargs, tokenizer_cfg=TokenizerConfig(max_peaks=16))
    model.train()

    samples = make_synthetic_smoke_samples(n_samples=4, tok_cfg=TokenizerConfig(max_peaks=16))
    batch = collate_w13c1_batch(samples)
    out = model.forward_loss(
        batch["spec_batch"],
        batch["pos_graphs"],
        batch["fp_targets"],
        pos_mol_indices=batch["mol_indices"],
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Every conditioning embedding must have non-zero grad & non-zero norm
    cond = model.spec_encoder.conditioner
    for name, emb in (
        ("adduct_emb", cond.adduct_emb),
        ("energy_emb", cond.energy_emb),
        ("polarity_emb", cond.polarity_emb),
        ("stepped_emb", cond.stepped_emb),
    ):
        assert emb.weight.grad is not None, f"{name} has None grad"
        assert torch.isfinite(emb.weight.grad).all(), f"{name} has non-finite grad"
        assert float(emb.weight.grad.norm()) > 0.0, f"{name} has zero grad"
        assert float(emb.weight.detach().norm()) > 0.0, f"{name} has zero norm"

    # Every module group must have non-zero gradient flow
    for gname, mod in model.module_groups().items():
        gnorm = sum(float(p.grad.norm()) for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0, f"Module group {gname!r} received zero gradient"

    # Scorer learnable scalars must have finite gradients
    for sname, param in (
        ("alpha_logit", model.scorer.alpha_logit),
        ("gamma_logit", model.scorer.gamma_logit),
        ("log_scale", model.scorer.log_scale),
        ("raw_ppm_beta", model.spec_encoder.peak_embedder.raw_ppm_beta),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Scalar {sname} missing/non-finite grad"


def test_same_formula_infonce_and_deduplicated_candidates() -> None:
    """Verify explicit L_same_formula loss over deduplicated candidate graphs with variable-K masking."""
    cfg = SubformulaRankerConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128, dropout=0.0, d_int=32, fp_hidden=64
    )
    gargs = {"num_encoder_layers": 1, "embedding_dim": 64, "ffn_embedding_dim": 128, "num_attention_heads": 4}
    model = SubformulaRankerModel(cfg=cfg, graphormer_args=gargs, tokenizer_cfg=TokenizerConfig(max_peaks=16))
    model.train()

    samples = make_synthetic_smoke_samples(n_samples=4, tok_cfg=TokenizerConfig(max_peaks=16))
    # Attach variable-K hard negatives (2 for sample 0, 1 for sample 1, 0 for sample 2, 2 shared for sample 3)
    samples[0]["hard_neg_graphs"] = [samples[1]["graph"], samples[2]["graph"]]
    samples[0]["hard_neg_mol_indices"] = [1, 2]
    samples[1]["hard_neg_graphs"] = [samples[0]["graph"]]
    samples[1]["hard_neg_mol_indices"] = [0]
    samples[3]["hard_neg_graphs"] = [samples[1]["graph"], samples[2]["graph"]]
    samples[3]["hard_neg_mol_indices"] = [1, 2]

    batch = collate_w13c1_batch(samples)
    # Deduplicated candidate count should equal 4 unique mol_idx (0, 1, 2, 3), NOT 4 + 5 = 9
    assert batch["cand_graphs"]["x"].shape[0] == 4
    assert batch["hn_cand_idx"].shape == (4, 2)
    assert batch["hn_valid"].tolist() == [[True, True], [True, False], [False, False], [True, True]]

    out = model.forward_loss(
        batch["spec_batch"],
        None,
        batch["fp_targets"],
        cand_graph_batch=batch["cand_graphs"],
        pos_cand_idx=batch["pos_cand_idx"],
        hn_cand_idx=batch["hn_cand_idx"],
        hn_valid=batch["hn_valid"],
        w_contrastive=0.5,
        w_same_formula=1.5,
        w_fp=2.0,
    )
    assert float(out["loss_same_formula"].detach().item()) > 0.0
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.scorer.log_scale.grad is not None and torch.isfinite(model.scorer.log_scale.grad).all()


# --------------------------------------------------------------------------- 4. 2-step CPU smoke + model_health


def test_two_step_cpu_smoke_passes_model_health_and_strict_reload(tmp_path: Path) -> None:
    """Run 2-step CPU training smoke test, verify pipeline/model_health.py PASS, and strict weights_only reload."""
    out_dir = tmp_path / "smoke_out"
    ap = build_train_argparser()
    args = ap.parse_args(
        [
            "--out-dir", str(out_dir),
            "--smoke-synthetic",
            "--device", "cpu",
            "--no-amp",
            "--epochs", "1",
            "--batch-size", "4",
            "--grad-accum", "1",
            "--d-model", "64",
            "--n-layers", "2",
            "--n-heads", "4",
            "--ffn-dim", "128",
            "--d-int", "32",
            "--fp-hidden", "64",
            "--max-peaks", "16",
            "--lr-new", "5e-3",
            "--lr-backbone", "5e-3",
            "--warmup-steps", "1",
            "--log-every", "1",
        ]
    )
    summary = train_w13c1(args)
    assert summary["global_step"] >= 2

    for fname in ("best.pt", "best_ema.pt", "last.pt", "resume_state.pt", "best.record.json", "last.record.json"):
        assert (out_dir / fname).is_file(), f"Missing expected artifact {fname}"

    # Validate with official pipeline/model_health.py
    rec = json.loads((out_dir / "last.record.json").read_text(encoding="utf-8"))
    failures = model_health.check_record(rec)
    assert failures == [], f"model_health.py failed: {failures}"

    # Strict weights_only=True reload
    reloaded, meta = SubformulaRankerModel.load(out_dir / "best.pt", device="cpu")
    assert reloaded.use_instrument_token is False
    assert reloaded.strip_stereo is False
    assert meta["effective_batch_size"] == 4


# --------------------------------------------------------------------------- 5. >100-atom unsimulable filter


def test_filter_simulable_smiles_excludes_over_100_atoms() -> None:
    """Verify >100 heavy-atom SMILES and invalid SMILES are filtered out cleanly before featurization."""
    valid_smi = "CC(=O)Oc1ccccc1C(=O)O"
    huge_smi = "C" * 120  # 120 heavy atoms (> MAX_HEAVY_ATOMS=100)
    bad_smi = "not_a_smiles_!!!"
    mask = filter_simulable_smiles([valid_smi, huge_smi, bad_smi], max_workers=1)
    assert mask.tolist() == [True, False, False]


def test_flatten_arrow_list_column_and_banned_file(tmp_path: Path) -> None:
    """Verify fork-safe PyArrow ChunkedArray flattening and banned_ik14.txt loading."""
    import pyarrow as pa

    c1 = pa.array([[100.1, 150.2], [200.3]], type=pa.list_(pa.float32()))
    c2 = pa.array([[50.5, 75.5, 90.0], []], type=pa.list_(pa.float32()))
    chunked = pa.chunked_array([c1, c2])
    keep = np.array([True, False, True, True], dtype=np.bool_)
    vals, offs = flatten_arrow_list_column(chunked, keep)
    assert isinstance(vals, np.ndarray) and vals.dtype == np.float32
    assert isinstance(offs, np.ndarray) and offs.dtype == np.int64
    assert offs.tolist() == [0, 2, 5, 5]
    np.testing.assert_allclose(vals[offs[0] : offs[1]], [100.1, 150.2], rtol=1e-5)
    np.testing.assert_allclose(vals[offs[1] : offs[2]], [50.5, 75.5, 90.0], rtol=1e-5)
    assert len(vals[offs[2] : offs[3]]) == 0

    bf = tmp_path / "banned_ik14.txt"
    bf.write_text("# comment\nBSYNRYMUTXBXSQ-UHFFFAOYSA-N\nRYYVLZVUVIJVGH\n", encoding="utf-8")
    loaded = load_banned_ik14_file(bf)
    assert loaded == {"BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH"}


def test_cube_hook_refuses_casmi() -> None:
    """Verify cube_hook.apply_w13c1_oof enforces strict CASMI lock."""
    hook_path = ROOT / "pipeline" / "results" / "track3_w13c_subformula_ranker" / "cube_hook.py"
    spec = importlib.util.spec_from_file_location("_test_w13c1_cube_hook", hook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
        mod.apply_w13c1_oof("casmi2022_transfer", {})


# --------------------------------------------------------------------------- 6. Isolated tarball CLI test


def test_isolated_tarball_train_cli_help(tmp_path: Path) -> None:
    """Build W13-C1 code tarball, extract outside repo, and run `python3 -I -m pipeline.subformula_ranker.train --help`."""
    launcher = _load_colab_launcher()
    tar_path = tmp_path / "w13c1_code.tar.gz"
    launcher.build_w13c1_code_tarball(tar_path, root=ROOT)
    assert tar_path.is_file()

    extract_dir = tmp_path / "isolated_code"
    extract_dir.mkdir()
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")

    assert (extract_dir / "pipeline" / "model_health.py").is_file()
    assert (extract_dir / "pipeline" / "subformula_ranker" / "train.py").is_file()
    assert not (extract_dir / "pipeline" / "results").exists()

    proc = subprocess.run(
        [sys.executable, "-I", str(extract_dir / "pipeline" / "subformula_ranker" / "train.py"), "--help"],
        cwd=str(extract_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "--max-wall-seconds" in proc.stdout
    assert "--grad-checkpointing" in proc.stdout


# --------------------------------------------------------------------------- 7. Mocked ColabSession signature test


def test_colab_launcher_mocked_session_signatures_and_margin(tmp_path: Path) -> None:
    """Verify exact ColabSession bound-method signatures, +5 min margin guard, and A100/L4 adaptation."""
    launcher = _load_colab_launcher()

    # Margin guard rejects < 300s
    with pytest.raises(ValueError, match="Safety margin too small"):
        launcher.validate_wall_margin(timeout_seconds=2700, max_wall_seconds=2500)
    launcher.validate_wall_margin(timeout_seconds=2700, max_wall_seconds=2340)

    # GPU profiles (effective B=512 with K=4 close isomers/anchor)
    assert launcher.gpu_batch_profile("A100")["batch_size"] == 128
    assert launcher.gpu_batch_profile("A100")["grad_accum"] == 4
    assert launcher.gpu_batch_profile("L4")["batch_size"] == 64
    assert launcher.gpu_batch_profile("L4")["grad_accum"] == 8
    assert launcher.gpu_batch_profile("L4")["grad_checkpointing"] is True

    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class FakeColabSession:
        def __init__(self, session, out_dir, *, gpus=("L4",), min_cu=800.0, allow_low_cu=False):
            self.session = session
            self.out_dir = out_dir
            # Match real ColabSession attribute name (`allocated_gpu`, NOT `.gpu`!)
            self.allocated_gpu = "L4"
            calls.append(("__init__", (session, str(out_dir)), {"gpus": gpus, "min_cu": min_cu}))

        def __enter__(self):
            calls.append(("__enter__", (), {}))
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("__exit__", (), {}))
            return False

        def exec_python(self, code: str, **kwargs):
            calls.append(("exec_python", (code,), kwargs))
            return subprocess.CompletedProcess(["colab"], 0, "CODE_UNPACKED_OK\n", "")

        def upload_file_chunked(self, local_path: Path, remote_path: str, **kwargs):
            calls.append(("upload_file_chunked", (str(local_path), remote_path), kwargs))
            return "deadbeef"

        def launch_detached(self, remote_cmd: str, *, job_prefix: str = "/content/job/run"):
            calls.append(("launch_detached", (remote_cmd,), {"job_prefix": job_prefix}))
            return job_prefix

        def poll_remote_job(
            self,
            *,
            job_prefix: str = "/content/job/run",
            timeout_seconds: int = 2700,
            stall_timeout_seconds: int = 600,
            **kwargs,
        ):
            calls.append(
                (
                    "poll_remote_job",
                    (),
                    {"job_prefix": job_prefix, "timeout_seconds": timeout_seconds, "stall_timeout_seconds": stall_timeout_seconds},
                )
            )
            return {"status": "done", "rc": 0}

        def download_file_chunked(self, remote_path: str, local_path: Path, **kwargs):
            calls.append(("download_file_chunked", (remote_path, str(local_path)), kwargs))
            Path(local_path).write_text("ok", encoding="utf-8")
            return "deadbeef"

    # Build tiny fake pack, glacier & simulable_mask files so uploads execute cleanly
    fake_pack = tmp_path / "pack"
    fake_pack.mkdir()
    for fn in launcher.PACK_UPLOAD_FILES:
        (fake_pack / fn).write_bytes(b"fake")
    fake_glacier = tmp_path / "s3_arm3_v2.pt"
    fake_glacier.write_bytes(b"fake")
    fake_mask = tmp_path / "simulable_mask.npy"
    np.save(fake_mask, np.array([True, True], dtype=np.bool_))

    def _fake_banned_exporter(p: Path) -> dict[str, int]:
        p.write_text("BSYNRYMUTXBXSQ\n", encoding="utf-8")
        return {"casmi_files_read": 0, "banned_ik14_total": 1}

    ap = launcher.build_argparser()
    args = ap.parse_args(
        [
            "--session", "w13c1-mock",
            "--gpu", "A100",
            "--fallback-gpu", "L4",
            "--timeout-seconds", "2700",
            "--max-wall-seconds", "2340",
            "--max-cu-budget", "12.0",
            "--pack-dir", str(fake_pack),
            "--simulable-mask", str(fake_mask),
            "--glacier-ckpt", str(fake_glacier),
            "--out-dir", str(tmp_path / "out"),
        ]
    )
    res = launcher.run_colab_launch(
        args,
        session_factory=FakeColabSession,
        banned_exporter=_fake_banned_exporter,
    )
    assert res["allocated_gpu"] == "L4"
    assert res["poll_result"]["rc"] == 0
    method_names = [c[0] for c in calls]
    for required in ("exec_python", "upload_file_chunked", "launch_detached", "poll_remote_job", "download_file_chunked"):
        assert required in method_names
    # Verify env setup installs rdkit/numba/pyarrow and asserts _HAS_NUMBA
    exec_code = [c[1][0] for c in calls if c[0] == "exec_python"][0]
    assert "rdkit" in exec_code and "numba" in exec_code and "_HAS_NUMBA" in exec_code
    # Verify banned_ik14.txt and simulable_mask.npy were uploaded
    uploaded_remotes = [c[1][1] for c in calls if c[0] == "upload_file_chunked"]
    assert "/content/pack/banned_ik14.txt" in uploaded_remotes
    assert "/content/pack/simulable_mask.npy" in uploaded_remotes
    launch_cmd = [c[1][0] for c in calls if c[0] == "launch_detached"][0]
    # Allocated L4 (A100 request -> L4 fallback) -> must select 64x8 + grad-checkpointing + K=4 + L_same_formula + -u
    assert "python3 -u -I " in launch_cmd
    assert "--batch-size 64" in launch_cmd
    assert "--grad-accum 8" in launch_cmd
    assert "--grad-checkpointing" in launch_cmd
    assert "--memory-bank-size 256" in launch_cmd
    assert "--hard-negs-per-anchor 4" in launch_cmd
    assert "--lambda-same-formula 1.5" in launch_cmd
    assert "--banned-ik14-file /content/pack/banned_ik14.txt" in launch_cmd
    assert "--simulable-mask /content/pack/simulable_mask.npy" in launch_cmd
    assert "model_health.py" in launch_cmd
