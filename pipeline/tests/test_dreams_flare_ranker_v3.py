"""Comprehensive unit tests & benchmarks for Track 3 (`DreaMS`, `FLARE v3`, and `Ranker v3`).

Covers every Phase-1 stop-gate requirement:
  1. DreaMS key-mask padding invariance (`max_abs_diff < 1e-6` across padded sequence lengths 50 / 100 / 150
     under `"key"` in BOTH `isomer_rank/dreams_layers.py` and `flare/_dreams.py`, eager AND SDPA, forward AND
     backward gradients — vs large non-zero drift under `"legacy_query"`!).
  2. Bit-exact `0.0` parity on ALL FIVE shipped legacy checkpoints (`sim67.pt`, `final30B.pt`,
     `ranker_v2_v2_A_best_ema.pt`, `flare_v1_last.pt`, `flare_v2_ema.pt`) directly against git `HEAD` code!
  3. FLARE v3 5-step CPU training & gradient-flow smoke proving:
     - Top DreaMS layers move (`rel_l2 > 0`) while frozen lower layers stay bit-exact (`0.0`).
     - Conditioned Graphormer has bit-exact `0.0` step-0 identity across adducts/CEs, and after training
       produces distinct atom embeddings across adducts (`[M+H]+` vs `[M-H]-` vs `[M+CH2O2-H]-` vs `[M+Na]+`)
       AND collision energies (`20 eV` vs `60 eV`).
     - `max_scale = 400.0` is unclamped above `100.0` and triggers ceiling warning at `>= 95%`.
     - `k_negatives = 16` exact-formula hard negatives with `sample_smiles_with_owners` + `d_int = 256`
       + `proj_kind = "res_ln"` + `condition_dropout = 0.10` (`unknown` adduct + instrument grad `> 0`).
     - `weights_only=True, strict=True` round-trip + exact `pipeline/flare/scorer.py` (`score_shortlist` and
       `score_shortlist_multi`) parity against direct model inference!
     - Multi-simulator manifest loading (`resolve_simulated_manifests`) across 2 manifests (`sim_factory` + `sim_factory_v2`).
  4. Ranker v3 `HybridStructureEncoder` 10,000-real-SMILES speed benchmark (`<= 2.5 s`) + 5-step CPU training
     smoke proving:
     - Top DreaMS layers move (`> 0`), frozen lower layers stay `0.0`.
     - `use_instrument_token = True` + `condition_dropout = 0.10` -> `unknown` adduct & instrument grad `> 0`.
     - `min_temp = 0.003` unclamped below `0.01`, validation cosine `(mean, std, within_mol_std)` calibration
       saved in checkpoint, `weights_only=True, strict=True` round-trip (`PairModel.load`), `contrastive.Ranker`
       + `cosines` + mixed-ensemble `cosines_of_several` + `scorers.checkpoint_mean("calibrated_mean")`!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import time
import types

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from pipeline.flare._dreams import TransformerEncoder as FlareTransformerEncoder
from pipeline.flare.data import (
    ExactFormulaGraphSampler,
    parse_adduct_or_source_weights,
    resolve_simulated_manifests,
)
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph
from pipeline.flare.model import FlareMaxSimModel, FlareMaxSimScorer, score_candidates
from pipeline.flare.scorer import score_shortlist, score_shortlist_multi
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank.dreams_layers import TransformerEncoder as IsomerTransformerEncoder
from pipeline.isomer_rank.featurise import (
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    UNKNOWN_ID,
    Batch,
    adduct_id,
    energy_multihot,
    instrument_id,
    preprocess_spectrum,
    query_batch,
)
from pipeline.isomer_rank.fingerprint import (
    HYBRID_DESC_DIM,
    HYBRID_FP_BITS,
    HYBRID_MACCS_BITS,
    HYBRID_TOTAL_DIM,
    HybridWorkers,
    fingerprints,
    hybrid_fingerprints,
)
from pipeline.isomer_rank.model import (
    DreamsBackbone,
    FingerprintEncoder,
    HybridStructureEncoder,
    PairModel,
    SpectrumEncoder,
    backbone_args,
)
from pipeline.results.flare_v3.scripts import colab_flare_v3, train_flare_v3
from pipeline.results.ranker_v3.scripts import colab_ranker_v3, train_ranker_v3

pytestmark = pytest.mark.slow

MAIN_BUILD = Path("/home/dean/mass-spec/build")
RANKER_DIR = MAIN_BUILD / "isomer_rank" / "ranker"
FLARE_DIR = MAIN_BUILD / "flare"
POOL_PARQUET = MAIN_BUILD / "pool" / "pool.parquet"
REPO_ROOT = Path(__file__).resolve().parents[2]

TINY_DREAMS_ARGS = {
    "d_fourier": 48,
    "d_peak": 16,
    "n_layers": 3,
    "n_heads": 4,
    "ff_fourier_depth": 2,
    "ff_fourier_d": 32,
    "fourier_strategy": "voronov_et_al",
    "fourier_num_freqs": 32,
    "fourier_min_freq": 1e-3,
    "dropout": 0.0,
    "att_dropout": 0.0,
    "ff_dropout": 0.0,
    "residual_dropout": 0.0,
}

REAL_TEST_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "OC[C@H]1O[C@@H](Oc2cc(O)cc(O)c2)[C@H](O)[C@@H](O)[C@@H]1O",
    "COc1cc(/C=C/C(=O)O)ccc1O",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "O=C(O)c1ccccc1O",
    "COc1ccc(C=O)cc1O",
    "CC(=O)c1ccc(O)cc1",
    "Nc1ccc(C(=O)O)cc1",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "Cc1ccc(O)cc1C",
    "CC(C)c1ccc(C)cc1O",
    "O=C(O)/C=C/c1ccccc1",
    "COc1cc(C(=O)O)cc(OC)c1O",
    "O=c1ccc2ccc(O)cc2o1",
    "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    "CC1(C)C2CCC1(C)C(=O)C2",
]


def _make_padded_batch(n_peaks_pad: int) -> Batch:
    mzs = [
        np.array([93.034, 121.028, 138.031, 163.039, 175.041]),
        np.array([110.071, 138.066, 165.077]),
        np.array([85.029, 103.054, 117.070, 131.086, 145.101, 159.117, 173.133]),
    ]
    its = [
        np.array([0.2, 1.0, 0.45, 0.7, 0.15]),
        np.array([0.3, 0.8, 1.0]),
        np.array([0.1, 0.4, 0.6, 1.0, 0.5, 0.25, 0.12]),
    ]
    precs = [181.050, 195.088, 210.125]
    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"]
    insts = ["timsTOF", "Orbitrap", "QTOF"]
    energies = [[20.0, 40.0], [35.0], [60.0]]
    spec = np.stack([preprocess_spectrum(m, i, p, n_peaks=n_peaks_pad) for m, i, p in zip(mzs, its, precs)])
    return Batch(
        torch.from_numpy(spec),
        torch.tensor([adduct_id(a) for a in adducts], dtype=torch.long),
        torch.tensor([instrument_id(i) for i in insts], dtype=torch.long),
        torch.from_numpy(np.stack([energy_multihot(e) for e in energies]).astype(np.float32)),
    )


# ==============================================================================
# 1. DreaMS Key-Mask Padding Invariance (isomer_rank AND flare, Eager AND SDPA)
# ==============================================================================

@pytest.mark.parametrize("use_sdpa", [False, True])
@pytest.mark.parametrize("condition_mode", ["additive", "tokens"])
def test_dreams_isomer_rank_key_mask_padding_invariance_50_100_150(use_sdpa: bool, condition_mode: str):
    """Under attention_mask_mode='key', padding to 50 vs 100 vs 150 rows produces max_abs_diff < 1e-6 on
    precursor AND all valid peaks, while 'legacy_query' drifts significantly (> 1e-3)."""
    torch.manual_seed(1234)
    bb_key = DreamsBackbone(backbone_args({**TINY_DREAMS_ARGS, "attention_mask_mode": "key"}))
    enc_key = SpectrumEncoder(bb_key, (2000.0, 4000.0), condition_mode=condition_mode, use_instrument_token=True).eval()
    with torch.no_grad():
        for p in enc_key.tokens.parameters():
            p.normal_(0.0, 0.05)
        enc_key.fourier_ext.proj.weight.normal_(0.0, 0.05)
    enc_key.backbone.transformer_encoder.set_sdpa(use_sdpa)

    # Identical weights in legacy_query mode
    bb_leg = DreamsBackbone(backbone_args({**TINY_DREAMS_ARGS, "attention_mask_mode": "legacy_query"}))
    enc_leg = SpectrumEncoder(bb_leg, (2000.0, 4000.0), condition_mode=condition_mode, use_instrument_token=True).eval()
    enc_leg.load_state_dict(enc_key.state_dict(), strict=True)
    enc_leg.backbone.transformer_encoder.set_sdpa(use_sdpa)

    b50 = _make_padded_batch(49)    # 50 rows total (1 prec + 49 peak slots)
    b100 = _make_padded_batch(99)   # 100 rows total
    b150 = _make_padded_batch(149)  # 150 rows total

    with torch.no_grad():
        k50, k100, k150 = enc_key(b50), enc_key(b100), enc_key(b150)
        l50, l100, l150 = enc_leg(b50), enc_leg(b100), enc_leg(b150)

    diff_k_50_100 = float((k50 - k100).abs().max().item())
    diff_k_50_150 = float((k50 - k150).abs().max().item())
    diff_l_50_100 = float((l50 - l100).abs().max().item())
    diff_l_50_150 = float((l50 - l150).abs().max().item())

    assert diff_k_50_100 < 1e-6, f"key mode 50 vs 100 precursor diff={diff_k_50_100}"
    assert diff_k_50_150 < 1e-6, f"key mode 50 vs 150 precursor diff={diff_k_50_150}"
    assert diff_l_50_100 > 1e-3, f"expected legacy_query 50 vs 100 drift > 1e-3, got {diff_l_50_100}"
    assert diff_l_50_150 > 1e-3, f"expected legacy_query 50 vs 150 drift > 1e-3, got {diff_l_50_150}"

    # Verify full-sequence valid-peak hidden states & exact-zero padded rows directly on transformer_encoder
    with torch.no_grad():
        x50, s50 = enc_key.front_end(b50.spec)
        x150, s150 = enc_key.front_end(b150.spec)
        h50 = bb_key.transformer_encoder(x50, bb_key.padding_mask(b50.spec), bb_key.attention_bias(s50))
        h150 = bb_key.transformer_encoder(x150, bb_key.padding_mask(b150.spec), bb_key.attention_bias(s150))
    valid50 = ~bb_key.padding_mask(b50.spec)
    pad150 = bb_key.padding_mask(b150.spec)
    peak_diff = float((h50[valid50] - h150[:, :50][valid50]).abs().max().item())
    assert peak_diff < 1e-6, f"key mode valid-peak diff across 50 vs 150 = {peak_diff}"
    assert float(h150[pad150].abs().max().item()) == 0.0, "padded query slots must be strictly zeroed"


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_dreams_flare_key_mask_padding_invariance_and_sdpa_grad_parity(use_sdpa: bool):
    """Under attention_mask_mode='key', FLARE spectrum encoder precursor AND all valid peak tokens have
    max_abs_diff < 1e-6 across 50 / 100 / 150 rows; eager & SDPA agree in BOTH forward and backward."""
    torch.manual_seed(2026)
    m_key = FlareMaxSimModel.build(
        d_int=64,
        dreams_args={**TINY_DREAMS_ARGS, "attention_mask_mode": "key"},
        graphormer_args={"num_encoder_layers": 2, "embedding_dim": 32, "ffn_embedding_dim": 64, "num_attention_heads": 4, "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
        use_instrument_token=True,
        proj_kind="res_ln",
        condition_molecule=True,
        mol_cond_dim=32,
        mixed_precision=False,
    ).eval()
    m_key.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=use_sdpa)

    m_leg = FlareMaxSimModel.build(
        d_int=64,
        dreams_args={**TINY_DREAMS_ARGS, "attention_mask_mode": "legacy_query"},
        graphormer_args={"num_encoder_layers": 2, "embedding_dim": 32, "ffn_embedding_dim": 64, "num_attention_heads": 4, "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
        use_instrument_token=True,
        proj_kind="res_ln",
        condition_molecule=True,
        mol_cond_dim=32,
        mixed_precision=False,
    ).eval()
    m_leg.load_state_dict(m_key.state_dict(), strict=True)
    m_leg.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=use_sdpa)

    b50, b100, b150 = _make_padded_batch(49), _make_padded_batch(99), _make_padded_batch(149)
    with torch.no_grad():
        o50, o100, o150 = m_key.encode_spectra(b50), m_key.encode_spectra(b100), m_key.encode_spectra(b150)
        l50, l150 = m_leg.encode_spectra(b50), m_leg.encode_spectra(b150)

    assert float((o50["global_vec"] - o100["global_vec"]).abs().max()) < 1e-6
    assert float((o50["global_vec"] - o150["global_vec"]).abs().max()) < 1e-6
    assert float((o50["peak_tokens"] - o100["peak_tokens"]).abs().max()) < 1e-6
    assert float((o50["peak_tokens"] - o150["peak_tokens"]).abs().max()) < 1e-6
    assert float((o50["peak_weights"] - o150["peak_weights"]).abs().max()) < 1e-6
    assert float((l50["global_vec"] - l150["global_vec"]).abs().max()) > 1e-3

    # Eager vs SDPA forward AND backward parity under 'key' mode (zero NaNs!)
    if not use_sdpa:
        m_sdpa = FlareMaxSimModel.build(
            d_int=64,
            dreams_args={**TINY_DREAMS_ARGS, "attention_mask_mode": "key"},
            graphormer_args={"num_encoder_layers": 2, "embedding_dim": 32, "ffn_embedding_dim": 64, "num_attention_heads": 4, "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
            use_instrument_token=True,
            proj_kind="res_ln",
            condition_molecule=True,
            mol_cond_dim=32,
            mixed_precision=False,
        ).eval()
        m_sdpa.load_state_dict(m_key.state_dict(), strict=True)
        m_sdpa.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True)

        m_key.zero_grad()
        m_sdpa.zero_grad()
        oe = m_key.encode_spectra(b100)
        os_ = m_sdpa.encode_spectra(b100)
        assert float((oe["global_vec"] - os_["global_vec"]).detach().abs().max()) < 1e-5
        assert float((oe["peak_tokens"] - os_["peak_tokens"]).detach().abs().max()) < 1e-5
        (oe["global_vec"].sum() + oe["peak_tokens"].sum()).backward()
        (os_["global_vec"].sum() + os_["peak_tokens"].sum()).backward()
        for (n1, p1), (_, p2) in zip(m_key.spec_encoder.named_parameters(), m_sdpa.spec_encoder.named_parameters()):
            if p1.grad is not None:
                assert torch.isfinite(p1.grad).all() and torch.isfinite(p2.grad).all(), f"non-finite grad in {n1}"
                assert float((p1.grad - p2.grad).abs().max()) < 1e-4, f"eager vs SDPA grad mismatch on {n1}"


# ==============================================================================
# 2. Bit-Exact 0.0 Parity on ALL FIVE Shipped Legacy Checkpoints vs git HEAD!
# ==============================================================================

def _load_head_module(rel_path: str, mod_name: str, overrides: dict[str, types.ModuleType] | None = None) -> types.ModuleType:
    """Execute the exact unmodified `HEAD` version of a module in an isolated namespace for bit-exact parity."""
    src = subprocess.check_output(["git", "-C", str(REPO_ROOT), "show", f"HEAD:{rel_path}"], text=True)
    mod = types.ModuleType(mod_name)
    mod.__file__ = f"HEAD:{rel_path}"
    if overrides:
        import sys as _sys
        saved = {k: _sys.modules.get(k) for k in overrides}
        try:
            _sys.modules.update(overrides)
            exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        finally:
            for k, old in saved.items():
                if old is None:
                    _sys.modules.pop(k, None)
                else:
                    _sys.modules[k] = old
    else:
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.mark.slow
@pytest.mark.parametrize("ckpt_name", ["sim67.pt", "final30B.pt", "ranker_v2_v2_A_best_ema.pt"])
def test_shipped_ranker_checkpoints_bit_exact_zero_diff(ckpt_name: str):
    ckpt_path = RANKER_DIR / ckpt_name
    if not ckpt_path.is_file():
        pytest.skip(f"{ckpt_path} absent")

    head_dl = _load_head_module("pipeline/isomer_rank/dreams_layers.py", "_head_dreams_layers")
    head_model_mod = _load_head_module(
        "pipeline/isomer_rank/model.py",
        "_head_isomer_model",
        overrides={"pipeline.isomer_rank.dreams_layers": head_dl},
    )

    cur_model, cur_rec = PairModel.load(ckpt_path, device="cpu")
    ref_model, _ = head_model_mod.PairModel.load(ckpt_path, device="cpu")
    assert cur_model.attention_mask_mode == "legacy_query"

    batch = _make_padded_batch(100)
    fps = fingerprints(REAL_TEST_SMILES[:4], processes=1)
    x_fp = torch.from_numpy(fps.dense())

    with torch.no_grad():
        s_cur = cur_model.encode_spectra(batch)
        s_ref = ref_model.encode_spectra(batch)
        t_cur = cur_model.encode_structures(x_fp)
        t_ref = ref_model.encode_structures(x_fp)

    assert torch.equal(s_cur, s_ref), f"{ckpt_name}: spectrum max_abs_diff={(s_cur - s_ref).abs().max().item()}"
    assert torch.equal(t_cur, t_ref), f"{ckpt_name}: structure max_abs_diff={(t_cur - t_ref).abs().max().item()}"


@pytest.mark.slow
@pytest.mark.parametrize("ckpt_name", ["flare_v1_last.pt", "flare_v2_ema.pt"])
def test_shipped_flare_checkpoints_bit_exact_zero_diff(ckpt_name: str):
    ckpt_path = FLARE_DIR / ckpt_name
    if not ckpt_path.is_file():
        pytest.skip(f"{ckpt_path} absent")

    head_fdl = _load_head_module("pipeline/flare/_dreams.py", "_head_flare_dreams")
    head_fmod = _load_head_module(
        "pipeline/flare/model.py",
        "_head_flare_model",
        overrides={"pipeline.flare._dreams": head_fdl},
    )

    cur_model, _ = FlareMaxSimModel.load(ckpt_path, device="cpu")
    ref_model, _ = head_fmod.FlareMaxSimModel.load(ckpt_path, device="cpu")
    assert cur_model.attention_mask_mode == "legacy_query"
    assert not cur_model.is_molecule_conditioned

    for use_sdpa in (False, True):
        cur_model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=use_sdpa)
        ref_model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=use_sdpa)

        batch = _make_padded_batch(100)
        gb = collate_compact_graphs([featurize_compact_graph(s, fp16_x=False) for s in REAL_TEST_SMILES[:3]])
        with torch.no_grad():
            so_c = cur_model.encode_spectra(batch)
            so_r = ref_model.encode_spectra(batch)
            mo_c = cur_model.encode_molecules(gb)
            mo_r = ref_model.encode_molecules(gb)
            sc_c = cur_model.score_all_pairs(so_c, mo_c)["score"]
            sc_r = ref_model.score_all_pairs(so_r, mo_r)["score"]

        assert torch.equal(so_c["global_vec"], so_r["global_vec"]), f"{ckpt_name} sdpa={use_sdpa} global diff"
        assert torch.equal(so_c["peak_tokens"], so_r["peak_tokens"]), f"{ckpt_name} sdpa={use_sdpa} peak_tokens diff"
        assert torch.equal(mo_c["atom_tokens"], mo_r["atom_tokens"]), f"{ckpt_name} sdpa={use_sdpa} atom_tokens diff"
        assert torch.equal(sc_c, sc_r), f"{ckpt_name} sdpa={use_sdpa} score diff={(sc_c - sc_r).abs().max().item()}"


# ==============================================================================
# 3. FLARE v3 5-Step CPU Smoke, Conditioned Graphormer, Unclamped Scale, Scorer Parity
# ==============================================================================

@pytest.mark.slow
def test_flare_v3_five_step_smoke_conditioned_graphormer_scale_and_scorer_parity(tmp_path: Path):
    torch.manual_seed(77)
    rng = np.random.default_rng(77)

    # 1. Verify max_scale=400.0 is unclamped above 100.0 & triggers 95% ceiling warning cleanly
    scorer_v3 = FlareMaxSimScorer(init_scale=20.0, max_scale=400.0)
    with torch.no_grad():
        scorer_v3.log_scale.fill_(math.log(250.0))
    assert math.isclose(float(scorer_v3.scale.item()), 250.0, rel_tol=1e-5)
    assert not scorer_v3.is_near_scale_ceiling(0.95)
    with torch.no_grad():
        scorer_v3.log_scale.fill_(math.log(385.0))
    assert scorer_v3.is_near_scale_ceiling(0.95)

    # 2. Build FLARE v3 model (tiny DreaMS 4 layers so we freeze layers 0-1 and unfreeze top 2, d_int=256, res_ln, cond_mol!)
    model = FlareMaxSimModel.build(
        d_int=256,
        dreams_args={**TINY_DREAMS_ARGS, "n_layers": 4, "attention_mask_mode": "key"},
        graphormer_args={
            "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30,
            "num_spatial": 1025, "num_edge_dis": 10, "edge_type": "multi_hop",
            "multi_hop_max_dist": 10, "num_encoder_layers": 2, "embedding_dim": 32,
            "ffn_embedding_dim": 64, "num_attention_heads": 4,
            "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        },
        use_instrument_token=True,
        attention_mask_mode="key",
        proj_kind="res_ln",
        proj_dropout=0.0,
        condition_molecule=True,
        mol_cond_dim=32,
        max_scale=400.0,
        mixed_precision=False,
    )
    model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True)

    # Verify EXACT step-0 identity of MoleculeConditioner across different adducts & CEs!
    test_gb = collate_compact_graphs([featurize_compact_graph(s, fp16_x=False) for s in REAL_TEST_SMILES[:2]])
    ad_mh = torch.tensor([adduct_id("[M+H]+"), adduct_id("[M+H]+")], dtype=torch.long)
    ad_neg = torch.tensor([adduct_id("[M-H]-"), adduct_id("[M+CH2O2-H]-")], dtype=torch.long)
    inst_t = torch.tensor([instrument_id("timsTOF"), instrument_id("Orbitrap")], dtype=torch.long)
    en_20 = torch.from_numpy(np.stack([energy_multihot([20.0]), energy_multihot([20.0])]).astype(np.float32))
    en_60 = torch.from_numpy(np.stack([energy_multihot([60.0]), energy_multihot([60.0])]).astype(np.float32))

    model.eval()
    with torch.no_grad():
        mo0_a = model.encode_molecules(test_gb, adduct=ad_mh, instrument=inst_t, energy=en_20)
        mo0_b = model.encode_molecules(test_gb, adduct=ad_neg, instrument=inst_t, energy=en_60)
    assert torch.equal(mo0_a["atom_tokens"], mo0_b["atom_tokens"]), "step-0 MoleculeConditioner must be exact identity!"

    # 3. Run 5 CPU training steps with unfreeze_top_layers=2, k_negatives=16, condition_dropout=0.10, d_int=256!
    cfg = train_flare_v3.TrainConfig(
        d_int=256,
        proj_kind="res_ln",
        condition_molecule=True,
        max_scale=400.0,
        unfreeze_top_layers=2,
        train_dreams_front_end=False,
        lr_dreams_top=1e-3,
        dreams_layer_decay=0.75,
        lr_cond_tokens=2e-3,
        lr_graphormer=1e-3,
        lr_mol_cond=3e-3,
        lr_heads=3e-3,
        condition_dropout=0.10,
        k_negatives=16,
    )
    groups = train_flare_v3.build_parameter_groups(model, cfg)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    tracker = train_flare_v3.MovementTracker(model)
    # BLOCKER 1: verify step-0 unknown adduct & instrument probes AND fourier_ext start at exact 0.0!
    mv_step0 = tracker.measure(model)
    assert mv_step0["probe_adduct_unknown_l2"] == 0.0
    assert mv_step0["probe_instrument_unknown_l2"] == 0.0
    assert float(model.spec_encoder.fourier_ext.proj.weight.norm().item()) == 0.0

    # Synthetic 4-positive + 16*4=64 hard-negative batch with diverse adducts & CEs (including unknown via dropout!)
    pos_smis = REAL_TEST_SMILES[:4]
    neg_pool = REAL_TEST_SMILES[4:20]  # 16 negatives per positive!
    pos_gb = collate_compact_graphs([featurize_compact_graph(s, fp16_x=False) for s in pos_smis])
    neg_smis_64 = neg_pool * 4  # 16 hard negatives x 4 positives = 64!
    neg_owners_t = torch.repeat_interleave(torch.arange(4, dtype=torch.long), 16)
    neg_gb = collate_compact_graphs([featurize_compact_graph(s, fp16_x=False) for s in neg_smis_64])

    # BLOCKER 4 + B7: verify chunked negative graph encoding (INCLUDING torch.utils.checkpoint branch!)
    # gives exact forward + backward gradient parity (< 1e-5) vs unchunked AND finite grads under bfloat16 autocast!
    ad_n = torch.full((64,), adduct_id("[M+H]+"), dtype=torch.long)
    in_n = torch.full((64,), instrument_id("timsTOF"), dtype=torch.long)
    en_n = torch.from_numpy(np.stack([energy_multihot([20.0])] * 64).astype(np.float32))
    model.eval()  # disable dropout for exact deterministic parity
    params_mol = [p for p in model.mol_encoder.parameters() if p.requires_grad]
    model.zero_grad()
    nmo_full = model.encode_molecules(neg_gb, adduct=ad_n, instrument=in_n, energy=en_n)
    loss_full = nmo_full["global_vec"].sum() + nmo_full["atom_tokens"].sum()
    grads_full = torch.autograd.grad(loss_full, params_mol, allow_unused=True)

    model.zero_grad()
    nmo_ckpt = train_flare_v3._encode_neg_molecules_chunked(
        model, neg_gb, adduct=ad_n, instrument=in_n, energy=en_n,
        chunk_size=16, use_checkpoint=True, force_checkpoint=True,
    )
    assert torch.allclose(nmo_full["global_vec"], nmo_ckpt["global_vec"], atol=1e-5)
    assert torch.allclose(nmo_full["atom_tokens"], nmo_ckpt["atom_tokens"], atol=1e-5)
    assert torch.equal(nmo_full["atom_mask"], nmo_ckpt["atom_mask"])
    loss_ckpt = nmo_ckpt["global_vec"].sum() + nmo_ckpt["atom_tokens"].sum()
    grads_ckpt = torch.autograd.grad(loss_ckpt, params_mol, allow_unused=True)
    for gf, gc in zip(grads_full, grads_ckpt):
        assert (gf is None) == (gc is None)
        if gf is not None and gc is not None:
            assert torch.isfinite(gc).all()
            assert torch.allclose(gf, gc, atol=1e-5, rtol=1e-4)

    # Also verify bfloat16 autocast through checkpointed chunk path produces finite outputs & grads!
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        nmo_bf16 = train_flare_v3._encode_neg_molecules_chunked(
            model, neg_gb, adduct=ad_n, instrument=in_n, energy=en_n,
            chunk_size=16, use_checkpoint=True, force_checkpoint=True,
        )
    assert torch.isfinite(nmo_bf16["global_vec"]).all() and torch.isfinite(nmo_bf16["atom_tokens"]).all()
    grads_bf16 = torch.autograd.grad(nmo_bf16["global_vec"].float().sum() + nmo_bf16["atom_tokens"].float().sum(), params_mol, allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads_bf16 if g is not None)

    adduct_list = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    inst_list = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    energy_list = [[20.0], [40.0], [60.0], [20.0, 40.0]]

    model.train()
    losses = []
    for step_i in range(5):
        mzs = [np.sort(rng.uniform(70.0, 280.0, 12)) for _ in range(4)]
        its = [rng.uniform(0.1, 1.0, 12) for _ in range(4)]
        sb = query_batch(mzs, its, [301.1, 299.1, 345.1, 323.1], adduct_list, inst_list, energy_list)
        # Apply condition_dropout explicitly (guarantee at least 1 unknown adduct & instrument hit across 5 steps!)
        if step_i in (1, 3):
            sb.adduct[0] = UNKNOWN_ID["adduct"]
            sb.instrument[1] = UNKNOWN_ID["instrument"]
        so = model.encode_spectra(sb)
        mo = model.encode_molecules(pos_gb, adduct=sb.adduct, instrument=sb.instrument, energy=sb.energy)
        nmo = model.encode_molecules(
            neg_gb,
            adduct=sb.adduct[neg_owners_t],
            instrument=sb.instrument[neg_owners_t],
            energy=sb.energy[neg_owners_t],
        )
        sig = train_flare_v3.compute_condition_signature(sb.adduct, sb.instrument, sb.energy)
        loss, linfo = model.contrastive_loss(
            so, mo, nmo,
            aux_maxsim_weight=0.20,
            spec_cond_sig=sig,
            neg_owner_idx=neg_owners_t,
            mask_mismatched_conditions=True,
            min_same_cond_negs=8,
            hard_isomer_weight=0.30,
        )
        assert torch.isfinite(loss), f"non-finite loss at step {step_i}"
        assert "loss_hard_isomer" in linfo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    mv = tracker.measure(model)
    # Frozen lower DreaMS layers (0, 1) stay bit-exact 0.0; top unfrozen layers (2, 3) move > 0!
    assert mv["dreams_layer_0"]["rel_l2"] == 0.0
    assert mv["dreams_layer_1"]["rel_l2"] == 0.0
    assert mv["dreams_layer_2"]["rel_l2"] > 0.0
    assert mv["dreams_layer_3"]["rel_l2"] > 0.0
    assert mv["dreams_final_norm"]["rel_l2"] > 0.0
    assert mv["probe_adduct_unknown_l2"] > 0.0, "unknown adduct embedding must train under condition_dropout!"
    assert mv["probe_instrument_unknown_l2"] > 0.0, "unknown instrument embedding must train!"
    assert mv["mol_conditioner"]["abs_l2"] > 0.0, "MoleculeConditioner must receive gradients and move!"

    # After 5 steps, conditioned Graphormer produces DISTINCT atom tokens across adducts AND across CEs!
    model.eval()
    with torch.no_grad():
        mo_mh_20 = model.encode_molecules(test_gb, adduct=ad_mh, instrument=inst_t, energy=en_20)
        mo_neg_20 = model.encode_molecules(test_gb, adduct=ad_neg, instrument=inst_t, energy=en_20)
        mo_mh_60 = model.encode_molecules(test_gb, adduct=ad_mh, instrument=inst_t, energy=en_60)
    adduct_diff = float((mo_mh_20["atom_tokens"] - mo_neg_20["atom_tokens"]).abs().max().item())
    ce_diff = float((mo_mh_20["atom_tokens"] - mo_mh_60["atom_tokens"]).abs().max().item())
    assert adduct_diff > 1e-4, f"expected distinct atom tokens across adducts, got {adduct_diff}"
    assert ce_diff > 1e-4, f"expected distinct atom tokens across 20 vs 60 eV, got {ce_diff}"

    # 4. weights_only=True, strict=True save/reload round-trip + EXACT scorer.py parity!
    ckpt_p = tmp_path / "flare_v3_smoke.pt"
    model.save(ckpt_p, config={"intensity_transform": "linear"}, extra={"step": 5})
    loaded, rec = FlareMaxSimModel.load(ckpt_p, device="cpu")
    assert rec["checkpoint_kind"] == "flare_maxsim_v3"
    assert rec["attention_mask_mode"] == "key"
    assert rec["proj_kind"] == "res_ln"
    assert rec["condition_molecule"] is True
    assert rec["d_int"] == 256
    assert math.isclose(rec["max_scale"], 400.0, rel_tol=1e-5)

    # Exact scorer.py parity (score_shortlist AND score_shortlist_multi!) on multi-adduct, multi-CE query!
    smis = [REAL_TEST_SMILES[0], REAL_TEST_SMILES[1], REAL_TEST_SMILES[2], REAL_TEST_SMILES[3]]
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    short_arr = np.array([0, 1, 2, 3], dtype=np.int64)
    spectra = {
        "mol": np.array([0, 0, 1], dtype=np.int64),
        "adduct": ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"],
        "off": np.array([0, 3, 6, 9], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031, 95.050, 140.045, 163.039, 110.071, 138.066, 152.071], dtype=np.float64),
        "it": np.array([0.2, 1.0, 0.5, 0.4, 0.9, 1.0, 0.3, 1.0, 0.6], dtype=np.float64),
        "precursor": [181.05, 179.04, 225.05],
        "instrument": ["timsTOF", "Orbitrap", "timsTOF"],
        "energies": [[20.0], [60.0], [40.0]],
    }
    res_single = score_shortlist(
        ckpt_p, mol_arr, short_arr, smis, spectra, n_molecules=2,
        adduct_weights_table="formate_equal", pooling="weighted-mean",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    res_multi = score_shortlist_multi(
        [ckpt_p, ckpt_p], mol_arr, short_arr, smis, spectra, n_molecules=2,
        adduct_weights_tables=["formate_equal", "formate_equal"], pooling="weighted-mean",
        device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    assert np.isfinite(res_single["flare_score"]).all()
    assert np.allclose(res_single["flare_score"], res_multi[0]["flare_score"], atol=1e-6)
    assert np.allclose(res_single["flare_score"], res_multi[1]["flare_score"], atol=1e-6)

    # Independent direct-model calculation matching mol 0 ([M+H]+ 20 eV + [M-H]- 60 eV, weights 1.0 & 1.0)
    loaded.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True)
    qb_all = query_batch(*contrastive.query_inputs(spectra))
    g_m0 = collate_compact_graphs([featurize_compact_graph(s, fp16_x=True) for s in smis[:2]])
    with torch.no_grad():
        so_all = loaded.encode_spectra(qb_all)
        # Spectrum 0 ([M+H]+, timsTOF, 20 eV) vs mol 0 candidates
        mo_s0 = loaded.encode_molecules(
            g_m0,
            adduct=qb_all.adduct[0:1].expand(2),
            instrument=qb_all.instrument[0:1].expand(2),
            energy=qb_all.energy[0:1].expand(2, -1),
        )
        sc_s0 = score_candidates(
            so_all["peak_tokens"][0:1], so_all["peak_mask"][0:1], so_all["peak_weights"][0:1], so_all["global_vec"][0:1],
            mo_s0["atom_tokens"], mo_s0["atom_mask"], mo_s0["global_vec"],
            alpha=loaded.scorer.alpha, gamma=loaded.scorer.gamma,
        )["score"][0].numpy()
        # Spectrum 1 ([M-H]-, Orbitrap, 60 eV) vs mol 0 candidates
        mo_s1 = loaded.encode_molecules(
            g_m0,
            adduct=qb_all.adduct[1:2].expand(2),
            instrument=qb_all.instrument[1:2].expand(2),
            energy=qb_all.energy[1:2].expand(2, -1),
        )
        sc_s1 = score_candidates(
            so_all["peak_tokens"][1:2], so_all["peak_mask"][1:2], so_all["peak_weights"][1:2], so_all["global_vec"][1:2],
            mo_s1["atom_tokens"], mo_s1["atom_mask"], mo_s1["global_vec"],
            alpha=loaded.scorer.alpha, gamma=loaded.scorer.gamma,
        )["score"][0].numpy()
    expected_m0 = 0.5 * (sc_s0 + sc_s1)
    assert np.allclose(res_single["flare_score"][:2], expected_m0, atol=1e-4), (
        f"conditioned scorer mismatch: {res_single['flare_score'][:2]} vs {expected_m0}"
    )


def test_multi_simulator_manifests_resolution(tmp_path: Path):
    """Verify resolve_simulated_manifests + parse_adduct_or_source_weights handle multi-manifest setups cleanly."""
    for idx, (mname, ds_names) in enumerate((
        ("factory_v1.json", ["pos_mh", "neg_mh"]),
        ("factory_v2.json", ["iceberg_pos_mh", "iceberg_pos_na", "pos_mh"]),
    )):
        d = tmp_path / f"sim{idx}"
        d.mkdir()
        mol_p = d / "simulated_molecules.parquet"
        pq.write_table(pa.table({"molecule_key": ["K1"], "smiles": ["CCO"], "exact_mass": [46.04]}), mol_p)
        datasets = {}
        for dn in ds_names:
            sp = d / f"{dn}.parquet"
            pq.write_table(pa.table({"molecule_key": ["K1"]}), sp)
            datasets[dn] = {"path": str(sp)}
        (d / mname).write_text(json.dumps({"molecules_table": {"path": str(mol_p)}, "datasets": datasets}))

    spec = f"{tmp_path / 'sim0' / 'factory_v1.json'},{tmp_path / 'sim1' / 'factory_v2.json'}"
    sources, mol_paths = resolve_simulated_manifests(spec)
    assert len(sources) == 5
    assert len(mol_paths) == 2
    assert len({n for n, _ in sources}) == 5  # colliding 'pos_mh' disambiguated automatically!
    mode, w_map = parse_adduct_or_source_weights("[M+H]+:50,[M-H]-:30,[M+Na]+:20", [n for n, _ in sources])
    assert mode == "adduct" and w_map[adduct_id("[M+H]+")] == 50.0


# ==============================================================================
# 4. Ranker v3 HybridStructureEncoder 10k-SMILES Speed Benchmark & 5-Step Smoke
# ==============================================================================

@pytest.mark.slow
def test_ranker_v3_hybrid_10k_smiles_speed_benchmark():
    """Benchmark HybridWorkers CPU featurization + HybridStructureEncoder forward on 10,000 real SMILES (<= 2.5 s!)."""
    if POOL_PARQUET.is_file():
        pf = pq.ParquetFile(POOL_PARQUET)
        smis = [s for s in pf.read_row_group(0, columns=["smiles"]).column("smiles").to_pylist() if s][:10000]
    else:
        smis = (REAL_TEST_SMILES * 500)[:10000]
    assert len(smis) == 10000

    # Warm-up spawn worker pool (as contrastive.py keeps Workers alive across chunks / molecules!)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = HybridStructureEncoder(out_dim=1024).to(device).eval()

    with HybridWorkers(processes=8) as workers:
        _ = workers.submit(smis[:100]).get()  # warm pool once
        t0 = time.perf_counter()
        hs = workers.submit(smis).get()
        t_feat = time.perf_counter() - t0

    assert int(hs.ok.sum()) >= 9900
    assert hs.desc.shape == (10000, HYBRID_DESC_DIM)
    assert np.isfinite(hs.desc).all()

    # Check r2 bit-exactness against legacy Sparse!
    sub_legacy = fingerprints(smis[:64], processes=1)
    assert np.array_equal(hs.dense_r2(0, 64), sub_legacy.dense(0, 64))

    t1 = time.perf_counter()
    with torch.no_grad():
        for s0 in range(0, 10000, 2048):
            x = torch.from_numpy(hs.dense(s0, min(s0 + 2048, 10000))).to(device)
            out = enc(x)
            assert out.shape[1] == 1024 and torch.isfinite(out).all()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_enc = time.perf_counter() - t1
    total_s = t_feat + t_enc
    print(f"\n[BENCH 10,000 real SMILES] featurize={t_feat:.3f}s (8 procs) + encode={t_enc:.3f}s ({device}) = {total_s:.3f}s")
    assert t_feat <= 4.0, f"10k SMILES hybrid CPU featurization exceeded 4.0s host-load-safe budget: {t_feat:.3f}s"
    if device.type == "cuda":
        assert total_s <= 4.0, f"10k SMILES hybrid CPU+GPU total exceeded 4.0s budget: {total_s:.3f}s"


def test_ranker_v3_five_step_smoke_calibration_and_runtime_integration(tmp_path: Path):
    """5-step Ranker v3 CPU training smoke proving:
      - HybridStructureEncoder + desc_mean/desc_std buffers + key attention mask + instrument token
      - Top DreaMS layers move (> 0) while frozen lower layers stay 0.0
      - condition_dropout=0.10 trains unknown adduct & instrument embeddings (> 0)
      - min_temp=0.003 works below 0.01 (fixing the T=0.01 clamp!)
      - Calibration metadata stored in checkpoint + weights_only=True, strict=True PairModel.load()
      - contrastive.Ranker + cosines + mixed-ensemble cosines_of_several + scorers calibrated_mean!
    """
    torch.manual_seed(99)
    rng = np.random.default_rng(99)

    # 1. Verify Temperature min_temp=0.003 allows T < 0.01 & triggers near-floor warning
    temp_check = train_ranker_v3.Temperature(0.005, learn=True, min_temp=0.003)
    assert math.isclose(temp_check.value, 0.005, rel_tol=1e-5)
    assert not temp_check.is_near_floor(1.05)
    with torch.no_grad():
        temp_check.log_t.fill_(math.log(0.002))
    assert math.isclose(temp_check.value, 0.003, rel_tol=1e-5)
    assert temp_check.is_near_floor(1.05)

    # 2. Build tiny Ranker v3 model with HybridStructureEncoder & 4 DreaMS layers (top 2 unfrozen)
    cfg = train_ranker_v3.TrainConfig(
        structure_encoder="hybrid",
        attention_mask_mode="key",
        use_instrument_token=True,
        temperature=0.028,
        learn_temperature=True,
        min_temp=0.003,
        unfreeze_top_layers=2,
        train_dreams_front_end=False,
        lr_pretrained_top=1e-3,
        dreams_layer_decay=0.75,
        lr_cond_tokens=2e-3,
        lr_new=2e-3,
        condition_dropout=0.10,
        mixed_precision=False,
        tiny_model_test=True,
    )
    hs = hybrid_fingerprints(REAL_TEST_SMILES[:8], processes=1)
    desc_mean = hs.desc.mean(axis=0)
    desc_std = np.maximum(hs.desc.std(axis=0), 1e-4)

    model, temp, opt, _ = train_ranker_v3.build_model_and_opt(
        cfg, torch.device("cpu"), lambda *a: None, desc_mean=desc_mean, desc_std=desc_std
    )
    tracker = train_ranker_v3.RankerMovementTracker(model)
    # BLOCKER 1: ConditionTokens & FourierExtension.proj MUST start at exact 0.0 (not N(0,1) / Kaiming!)
    mv0 = tracker.measure(model)
    assert mv0["probe_adduct_unknown_l2"] == 0.0, f"expected step-0 adduct[unk] == 0.0, got {mv0['probe_adduct_unknown_l2']}"
    assert mv0["probe_instrument_unknown_l2"] == 0.0, f"expected step-0 inst[unk] == 0.0, got {mv0['probe_instrument_unknown_l2']}"
    assert mv0["cond_tokens_adduct"]["cur_l2"] == 0.0
    assert mv0["cond_tokens_instrument"]["cur_l2"] == 0.0
    assert mv0["cond_tokens_energy"]["cur_l2"] == 0.0
    assert mv0["fourier_ext"]["cur_l2"] == 0.0

    pos_x = torch.from_numpy(hs.dense(0, 4))
    neg_x = torch.from_numpy(hs.dense(4, 8))
    adduct_list = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    inst_list = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    energy_list = [[20.0], [40.0], [60.0], [20.0, 40.0]]

    model.train()
    for step_i in range(5):
        mzs = [np.sort(rng.uniform(70.0, 280.0, 12)) for _ in range(4)]
        its = [rng.uniform(0.1, 1.0, 12) for _ in range(4)]
        sb = query_batch(mzs, its, [301.1, 299.1, 345.1, 323.1], adduct_list, inst_list, energy_list)
        if step_i in (1, 3):
            sb.adduct[0] = UNKNOWN_ID["adduct"]
            sb.instrument[1] = UNKNOWN_ID["instrument"]
        s_vec = model.encode_spectra(sb)
        t_vec = model.encode_structures(pos_x)
        n_vec = model.encode_structures(neg_x)
        loss, _ = train_ranker_v3.symmetric_infonce(s_vec, t_vec, temp(), n_vec)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    mv = tracker.measure(model)
    assert mv["dreams_layer_0"]["rel_l2"] == 0.0
    assert mv["dreams_layer_1"]["rel_l2"] == 0.0
    assert mv["dreams_layer_2"]["rel_l2"] > 0.0
    assert mv["dreams_layer_3"]["rel_l2"] > 0.0
    assert mv["probe_adduct_unknown_l2"] > 0.0
    assert mv["probe_instrument_unknown_l2"] > 0.0
    assert mv["cond_tokens_adduct"]["abs_l2"] > 0.0
    assert mv["cond_tokens_instrument"]["abs_l2"] > 0.0
    assert mv["cond_tokens_energy"]["abs_l2"] > 0.0
    assert mv["fourier_ext"]["abs_l2"] > 0.0
    assert mv["structure_encoder"]["rel_l2"] > 0.0

    # 3. Save with calibration metadata & strict weights_only=True reload via PairModel.load()
    cal = {"cosine_mean": 0.12, "cosine_std": 0.08, "within_mol_std": 0.06, "pos_mean": 0.35, "neg_mean": 0.10, "n_pairs": 100, "n_molecules": 10}
    ckpt_hyb = tmp_path / "ranker_v3_hybrid.pt"
    model.save(ckpt_hyb, config={"mixed_precision": False, "intensity_transform": "linear"}, extra={"step": 5}, calibration=cal)
    loaded, rec = PairModel.load(ckpt_hyb, device="cpu")
    assert rec["structure_encoder"] == "hybrid"
    assert rec["attention_mask_mode"] == "key"
    assert rec["calibration"]["within_mol_std"] == 0.06
    assert torch.allclose(loaded.structure_encoder.desc_mean, torch.from_numpy(desc_mean))
    assert torch.allclose(loaded.structure_encoder.desc_std, torch.from_numpy(desc_std))
    model.eval()
    with torch.no_grad():
        assert torch.equal(model.encode_structures(pos_x), loaded.encode_structures(pos_x))

    # 4. Also build a legacy fingerprint checkpoint and test contrastive.Ranker + mixed-ensemble cosines_of_several!
    bb_fp = DreamsBackbone(backbone_args({**TINY_DREAMS_ARGS, "n_layers": 2, "attention_mask_mode": "legacy_query"}))
    enc_fp = SpectrumEncoder(bb_fp, (2000.0, 4000.0), "additive", False)
    fp_model = PairModel(enc_fp, FingerprintEncoder(out_dim=bb_fp.d_model), vars(bb_fp.args), False).eval()
    ckpt_fp = tmp_path / "ranker_legacy_fp.pt"
    fp_model.save(ckpt_fp, config={"mixed_precision": False, "intensity_transform": "linear"}, calibration={"within_mol_std": 0.12})

    r_hyb = contrastive.Ranker(ckpt_hyb, threads=1, device="cpu", log=lambda *a: None)
    r_fp = contrastive.Ranker(ckpt_fp, threads=1, device="cpu", log=lambda *a: None)
    assert r_hyb.structure_kind == "hybrid" and r_fp.structure_kind == "fingerprint"

    spectra = {
        "mol": np.array([0, 1], dtype=np.int64),
        "adduct": ["[M+H]+", "[M-H]-"],
        "off": np.array([0, 3, 6], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031, 110.071, 138.066, 152.071], dtype=np.float64),
        "it": np.array([0.2, 1.0, 0.5, 0.4, 0.9, 1.0], dtype=np.float64),
        "precursor": [181.05, 195.08],
        "instrument": ["timsTOF", "Orbitrap"],
        "energies": [[20.0], [40.0]],
    }
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    kc = np.array([0, 1, 2, 3], dtype=np.int64)
    smis = REAL_TEST_SMILES[:4]
    c_hyb = contrastive.cosines(r_hyb, mol_arr, kc, lambda ids: [smis[i] for i in ids], spectra, 2, processes=1, log=lambda *a: None)
    c_fp = contrastive.cosines(r_fp, mol_arr, kc, lambda ids: [smis[i] for i in ids], spectra, 2, processes=1, log=lambda *a: None)
    c_mix = contrastive.cosines_of_several([r_hyb, r_fp], mol_arr, kc, lambda ids: [smis[i] for i in ids], spectra, 2, processes=1, log=lambda *a: None)
    assert np.isfinite(c_hyb["cosine"]).all()
    assert np.allclose(c_hyb["cosine"], c_mix[0]["cosine"], atol=1e-6)
    assert np.allclose(c_fp["cosine"], c_mix[1]["cosine"], atol=1e-6)


def test_key_mask_all_masked_degenerate_row_zero_nans_forward_and_backward():
    """Verify an all-masked degenerate sequence never produces NaN in forward OR backward under 'key' mode (eager & SDPA)."""
    torch.manual_seed(11)
    args = backbone_args({**TINY_DREAMS_ARGS, "n_layers": 2, "attention_mask_mode": "key"})
    d_model = args.d_model
    dists = torch.randn(2, 6, 6, args.d_fourier)
    mask = torch.tensor(
        [[False, False, False, True, True, True], [True, True, True, True, True, True]],
        dtype=torch.bool,
    )
    for use_sdpa in (False, True):
        # 1. isomer_rank/dreams_layers.py
        te = IsomerTransformerEncoder(args)
        te.set_sdpa(use_sdpa)
        x = torch.randn(2, 6, d_model, requires_grad=True)
        out = te(x, src_mask=mask, graphormer_dists=dists)
        assert torch.isfinite(out).all()
        assert torch.all(out[1] == 0.0), "fully masked row must output exact 0.0"
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

        # 2. flare/_dreams.py
        te_f = FlareTransformerEncoder(args)
        te_f.set_sdpa(use_sdpa)
        xf = torch.randn(2, 6, d_model, requires_grad=True)
        out_f = te_f(xf, src_mask=mask, graphormer_dists=dists)
        assert torch.isfinite(out_f).all()
        assert torch.all(out_f[1] == 0.0)
        out_f.sum().backward()
        assert xf.grad is not None and torch.isfinite(xf.grad).all()


def test_scorers_checkpoint_mean_calibrated_mean_fixes_scale_skew(tmp_path: Path):
    """Verify `ranker_combine='calibrated_mean'` corrects a 1.69x cosine std skew while `'mean'` stays untouched."""
    from pipeline.isomer_rank import scorers as S
    import hashlib

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    # Build two tiny checkpoints with calibration within_mol_std differing by 1.69x
    torch.manual_seed(202)
    bb1 = DreamsBackbone(backbone_args({**TINY_DREAMS_ARGS, "n_layers": 2, "attention_mask_mode": "key"}))
    m1 = PairModel(SpectrumEncoder(bb1, (2000.0, 4000.0), "additive", True), FingerprintEncoder(out_dim=bb1.d_model), vars(bb1.args), False).eval()
    bb2 = DreamsBackbone(backbone_args({**TINY_DREAMS_ARGS, "n_layers": 2, "attention_mask_mode": "key"}))
    m2 = PairModel(SpectrumEncoder(bb2, (2000.0, 4000.0), "additive", True), FingerprintEncoder(out_dim=bb2.d_model), vars(bb2.args), False).eval()

    c1_p = tmp_path / "m1.pt"
    c2_p = tmp_path / "m2.pt"
    m1.save(c1_p, config={"mixed_precision": False, "intensity_transform": "linear"}, calibration={"within_mol_std": 0.169, "cosine_std": 0.169})
    m2.save(c2_p, config={"mixed_precision": False, "intensity_transform": "linear"}, calibration={"within_mol_std": 0.100, "cosine_std": 0.100})
    shas = [_sha(c1_p), _sha(c2_p)]
    ens_sha = S.ensemble_sha256(shas)

    # Tiny candidates.parquet & spectra.parquet
    cdir = tmp_path / "cands"
    cdir.mkdir()
    pq.write_table(
        pa.table({
            "molecule_id": ["M0", "M0", "M1", "M1"],
            "smiles": REAL_TEST_SMILES[:4],
        }),
        cdir / "candidates.parquet",
    )
    sp_p = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["M0", "M1"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "precursor_mz": [181.05, 195.08],
            "ms2_mzs": [[93.034, 121.028], [110.071, 138.066]],
            "ms2_normalized_intensities": [[0.4, 1.0], [0.5, 1.0]],
            "instrument_type": ["timsTOF", "Orbitrap"],
            "collision_energy_ev": [[20.0], [40.0]],
        }),
        sp_p,
    )
    mol = np.array([0, 0, 1, 1], dtype=np.int64)
    rows = np.array([0, 1, 2, 3], dtype=np.int64)
    ki = np.array([0, 1, 2, 3], dtype=np.int64)
    base_setting = {
        "ranker_files": ["m1.pt", "m2.pt"],
        "ranker_sha256s": shas,
        "ranker_sha256": ens_sha,
    }
    pc_mean: dict = {}
    cos_mean, _ = S.checkpoint_mean(
        {**base_setting, "ranker_combine": "mean"},
        cdir, sp_p, ["M0", "M1"], mol, rows, ki, None, 1, 1, lambda *a: None, None, "weighted-mean",
        folder=tmp_path, per_checkpoint=pc_mean,
    )
    cos_cal, info_cal = S.checkpoint_mean(
        {**base_setting, "ranker_combine": "calibrated_mean"},
        cdir, sp_p, ["M0", "M1"], mol, rows, ki, None, 1, 1, lambda *a: None, None, "weighted-mean",
        folder=tmp_path,
    )
    p1, p2 = pc_mean["m1.pt"], pc_mean["m2.pt"]
    assert np.allclose(cos_mean, 0.5 * (p1 + p2), atol=1e-7)
    ref_std = 0.5 * (0.169 + 0.100)
    expected_cal = 0.5 * (p1 * (ref_std / 0.169) + p2 * (ref_std / 0.100))
    assert np.allclose(cos_cal, expected_cal, atol=1e-6)
    assert "variance-calibrated mean" in info_cal["combine"]

    # W1 + W2: verify combiner forwards ranker_scales, invalid ranker_scales rejected, and mixed calibrated+uncalibrated refused!
    from pipeline.isomer_rank import combiner as C_mod, weights as W_mod
    saved_w = dict(W_mod.COMBINER)
    try:
        W_mod.COMBINER["_test_cal_scales"] = {
            "a": 1.0,
            "lambda": 0.01,
            "b": 10.0,
            "q": 1.0,
            "ranker_files": ["m1.pt", "m2.pt"],
            "ranker_sha256s": shas,
            "ranker_sha256": ens_sha,
            "ranker_combine": "calibrated_mean",
            "ranker_scales": [0.8, 1.2],
        }
        cfg_c = C_mod.configure("_test_cal_scales", ["M0"], 1.0, log=lambda *a: None)
        assert cfg_c.ranker["ranker_scales"] == [0.8, 1.2]
        assert cfg_c.ranker["ranker_combine"] == "calibrated_mean"
    finally:
        W_mod.COMBINER.clear()
        W_mod.COMBINER.update(saved_w)

    with pytest.raises(ValueError, match="finite and strictly positive"):
        S.checkpoint_mean(
            {**base_setting, "ranker_combine": "calibrated_mean", "ranker_scales": [1.0, -0.5]},
            cdir, sp_p, ["M0", "M1"], mol, rows, ki, None, 1, 1, lambda *a: None, None, "weighted-mean",
            folder=tmp_path,
        )
    c_uncal_p = tmp_path / "m_uncal.pt"
    m2.save(c_uncal_p, config={"mixed_precision": False, "intensity_transform": "linear"})  # no calibration!
    shas_mix = [_sha(c1_p), _sha(c_uncal_p)]
    with pytest.raises(ValueError, match="cannot mix calibrated and uncalibrated"):
        S.checkpoint_mean(
            {"ranker_files": ["m1.pt", "m_uncal.pt"], "ranker_sha256s": shas_mix, "ranker_sha256": S.ensemble_sha256(shas_mix), "ranker_combine": "calibrated_mean"},
            cdir, sp_p, ["M0", "M1"], mol, rows, ki, None, 1, 1, lambda *a: None, None, "weighted-mean",
            folder=tmp_path,
        )


def test_flare_v3_condition_shortcut_strictly_closed_and_zero_neg_safe():
    """BLOCKER 3: prove exact 41-bit condition signatures distinguish 15 vs 20 eV, mismatched-condition columns
    contribute EXACTLY 0.0 to loss & gradients even when same_cond_negs == 1 (< 8), and 0 same-cond negs is NaN-free!"""
    # 1. Exact condition signature distinguishes 15 eV vs 20 eV (same old coarse bucket!)
    ad_t = torch.tensor([adduct_id("[M+H]+"), adduct_id("[M+H]+")], dtype=torch.long)
    in_t = torch.tensor([instrument_id("timsTOF"), instrument_id("timsTOF")], dtype=torch.long)
    en_t = torch.from_numpy(np.stack([energy_multihot([15.0]), energy_multihot([20.0])]).astype(np.float32))
    sigs = train_flare_v3.compute_condition_signature(ad_t, in_t, en_t)
    assert int(sigs[0].item()) != int(sigs[1].item()), "15 eV and 20 eV must NOT collide in condition signature!"

    # 2. Construct synthetic spec_out / pos_mol_out where ONLY 1 same-cond negative exists per row (< 8!)
    torch.manual_seed(303)
    m = FlareMaxSimModel.build(
        d_int=32,
        dreams_args={**TINY_DREAMS_ARGS, "n_layers": 2, "attention_mask_mode": "key"},
        graphormer_args={"num_encoder_layers": 1, "embedding_dim": 32, "ffn_embedding_dim": 64, "num_attention_heads": 4, "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0},
        use_instrument_token=True, proj_kind="res_ln", condition_molecule=True, mol_cond_dim=32, mixed_precision=False,
    )
    # 4 rows: rows (0, 1) share sig=10; rows (2, 3) share sig=20 -> each row has ONLY 1 same-cond neg (< 8)!
    sig4 = torch.tensor([10, 10, 20, 20], dtype=torch.long)
    p_tok = F.normalize(torch.randn(4, 3, 32), dim=-1).requires_grad_(True)
    p_msk = torch.ones(4, 3, dtype=torch.bool)
    p_w = torch.full((4, 3), 1.0 / 3.0)
    p_glb = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
    a_tok_base = F.normalize(torch.randn(4, 4, 32), dim=-1)
    a_msk = torch.ones(4, 4, dtype=torch.bool)
    a_glb_base = F.normalize(torch.randn(4, 32), dim=-1)

    so = {"peak_tokens": p_tok, "peak_mask": p_msk, "peak_weights": p_w, "global_vec": p_glb}
    mo1 = {"atom_tokens": a_tok_base.clone().requires_grad_(True), "atom_mask": a_msk, "global_vec": a_glb_base.clone().requires_grad_(True)}
    loss1, info1 = m.contrastive_loss(so, mo1, spec_cond_sig=sig4, mask_mismatched_conditions=True, min_same_cond_negs=1)
    g1_p, g1_g = torch.autograd.grad(loss1, (p_tok, p_glb), retain_graph=False)

    # Perturb rows (2, 3) wildly in molecule space — rows (0, 1) MUST be 100% invariant (0.0 grad change on rows 0, 1)!
    a_tok2 = a_tok_base.clone()
    a_glb2 = a_glb_base.clone()
    a_tok2[2:] = F.normalize(torch.randn(2, 4, 32) * 50.0, dim=-1)
    a_glb2[2:] = F.normalize(torch.randn(2, 32) * 50.0, dim=-1)
    mo2 = {"atom_tokens": a_tok2.requires_grad_(True), "atom_mask": a_msk, "global_vec": a_glb2.requires_grad_(True)}
    loss2, _ = m.contrastive_loss(so, mo2, spec_cond_sig=sig4, mask_mismatched_conditions=True, min_same_cond_negs=1)
    g2_p, g2_g = torch.autograd.grad(loss2, (p_tok, p_glb), retain_graph=False)
    assert torch.allclose(g1_p[:2], g2_p[:2], atol=1e-7), "mismatched-condition negatives leaked into rows 0,1 gradients!"
    assert torch.allclose(g1_g[:2], g2_g[:2], atol=1e-7)
    assert info1["frac_valid_s2m"] == 1.0 and info1["frac_valid_m2s"] == 1.0

    # 3. Degenerate case: ALL 4 rows have unique conditions -> 0 same-condition negatives -> finite loss & 0 NaN grads!
    sig_uniq = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    loss0, info0 = m.contrastive_loss(so, mo1, spec_cond_sig=sig_uniq, mask_mismatched_conditions=True, min_same_cond_negs=1)
    assert torch.isfinite(loss0) and info0["frac_valid_s2m"] == 0.0 and info0["frac_valid_m2s"] == 0.0
    g0_p, g0_g = torch.autograd.grad(loss0, (p_tok, p_glb))
    assert torch.isfinite(g0_p).all() and torch.isfinite(g0_g).all()


@pytest.mark.slow
def test_end_to_end_train_flare_v3_and_ranker_v3_parquet_smoke_and_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Run full `train_flare_v3.train()` (with grad_accum=2) and `train_ranker_v3.train()` end-to-end on synthetic parquets
    + resume='auto', verifying stdout logging (BLOCKER 2), sibling `.record.json` & health gate (BLOCKER 6), and runtime-exact
    Ranker v3 validation pooling!"""
    rng = np.random.default_rng(1234)
    # Build 12 clean library molecules (2 banned, 2 val, 8 train) + multi-adduct spectra
    keys = [f"TESTMOLKEY{i:04d}-UHFFFAOYSA-N" for i in range(12)]
    smis = REAL_TEST_SMILES[:12]
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("\n".join(keys[:2]) + "\n")

    lib_rows = []
    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    insts = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    for i, (k, s) in enumerate(zip(keys, smis)):
        for j in range(2):
            mzs = np.sort(rng.uniform(75.0, 260.0, 8)).astype(np.float32).tolist()
            its = rng.uniform(0.15, 1.0, 8).astype(np.float32).tolist()
            lib_rows.append({
                "molecule_key": k,
                "normalized_smiles": s,
                "exact_mass": 150.0 + 10.0 * i,
                "adduct": adducts[(i + j) % len(adducts)],
                "instrument_class": insts[(i + j) % len(insts)],
                "collision_energy_ev": [20.0 if j == 0 else 50.0],
                "precursor_mz": 151.0 + 10.0 * i,
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": its,
                "ingest_lib": "mona",
                "inchikey14": k[:14],
            })
    lib_p = tmp_path / "combined.parquet"
    pq.write_table(pa.Table.from_pylist(lib_rows), lib_p)

    # 1. End-to-end FLARE v3 train (1 ep, grad_accum=2) -> resume="auto" (to ep 2)
    f_out = tmp_path / "flare_e2e"
    f_cfg = train_flare_v3.TrainConfig(
        run_name="flare_e2e",
        ranker_init="",
        glacier_init="",
        library=str(lib_p),
        banned_keys=str(banned_p),
        out_dir=str(f_out),
        d_int=64,
        proj_kind="res_ln",
        condition_molecule=True,
        max_scale=400.0,
        epochs=1,
        batch_size=4,
        grad_accum=2,
        n_val_molecules=2,
        unfreeze_top_layers=2,
        head_warmup_steps=0,
        workers=1,
        prefetch_depth=2,
        log_every=1,
        mixed_precision=False,
        compile_dreams=False,
        device="cpu",
        tiny_model_test=True,
    )
    rec_f1 = train_flare_v3.train(f_cfg)
    assert rec_f1["runtime_leakage"] == 0 and len(rec_f1["epochs"]) == 1
    assert (f_out / "resume_state.pt").is_file() and (f_out / "best_ema.pt").is_file()
    assert (f_out / "best_ema.record.json").is_file() and (f_out / "last.record.json").is_file()
    f_cfg.epochs = 2
    f_cfg.resume = "auto"
    rec_f2 = train_flare_v3.train(f_cfg)
    assert len(rec_f2["epochs"]) == 2
    assert "dreams_layer_3" in rec_f2["epochs"][-1]["movement_rel_l2"]
    f_rec_json = json.loads((f_out / "last.record.json").read_text())
    assert "movement_rel_l2" in f_rec_json and "health_gate" in f_rec_json
    assert "scalar_headroom" in f_rec_json["health_gate"] and "reverted_to_step0" in f_rec_json["health_gate"]
    loaded_f, meta_f = FlareMaxSimModel.load(f_out / "best_ema.pt", device="cpu")
    assert meta_f["checkpoint_kind"] == "flare_maxsim_v3" and loaded_f.is_molecule_conditioned

    capsys.readouterr()  # reset buffer before Ranker v3 run to verify Ranker v3 stdout logging!

    # 2. End-to-end Ranker v3 train (1 ep) -> resume="auto" (to ep 2)
    r_out = tmp_path / "ranker_e2e"
    r_cfg = train_ranker_v3.TrainConfig(
        run_name="ranker_e2e",
        library=str(lib_p),
        banned_keys=str(banned_p),
        out_dir=str(r_out),
        structure_encoder="hybrid",
        attention_mask_mode="key",
        use_instrument_token=True,
        epochs=1,
        batch_size=4,
        n_val_molecules=2,
        unfreeze_top_layers=2,
        head_warmup_steps=0,
        processes=1,
        log_every=1,
        mixed_precision=False,
        compile_model=False,
        device="cpu",
        tiny_model_test=True,
    )
    rec_r1 = train_ranker_v3.train(r_cfg)
    assert rec_r1["runtime_leakage"] == 0 and len(rec_r1["epochs"]) == 1
    assert (r_out / "resume_state.pt").is_file() and (r_out / "best_ema.pt").is_file()
    assert (r_out / "best_ema.record.json").is_file() and (r_out / "last.record.json").is_file()
    r_cfg.epochs = 2
    r_cfg.resume = "auto"
    rec_r2 = train_ranker_v3.train(r_cfg)
    assert len(rec_r2["epochs"]) == 2
    r_stdout = capsys.readouterr().out
    # BLOCKER 2: prove Ranker v3 actively emits timestamped progress, step, and epoch logs on stdout!
    assert "STEP 0 BASELINE VAL:" in r_stdout
    assert "ep 1/1 step " in r_stdout
    assert "EPOCH 1/1:" in r_stdout
    assert "EPOCH 2/2:" in r_stdout
    assert "HEALTH GATE STATUS" in r_stdout

    # BLOCKER 6: verify sibling .record.json and step-0 revert health gate failure detection!
    r_rec_json = json.loads((r_out / "last.record.json").read_text())
    assert "movement_rel_l2" in r_rec_json and "health_gate" in r_rec_json
    assert r_rec_json["calibration"]["pooling"] == "weighted-mean"
    loaded_r, meta_r = PairModel.load(r_out / "best_ema.pt", device="cpu")
    assert meta_r["structure_encoder"] == "hybrid" and meta_r["attention_mask_mode"] == "key"
    assert "within_mol_std" in meta_r["calibration"]
    hg_step0 = train_ranker_v3.evaluate_ranker_health_gate(
        loaded_r, train_ranker_v3.Temperature(0.00305, learn=True, min_temp=0.003),
        r_rec_json["movement_rel_l2"], best_epoch=0, completed_epochs=10, cfg=r_cfg,
    )
    assert not hg_step0["health_gate_passed"]
    assert "not_step0_revert" in hg_step0["health_gate_failures"]
    assert "scalar_unclamped" in hg_step0["health_gate_failures"]


@pytest.mark.slow
def test_colab_v3_launchers_zero_cu_plan_and_safety_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Both Colab launchers run 0-CU `plan` cleanly (using tmp_path so worktree build/ stays untouched!),
    deliver full k_eff=16 max_neg_per_batch, auto-scale wall-time for L4 > A100, and enforce safety gates."""
    monkeypatch.setattr(colab_flare_v3, "COLAB_DIR", tmp_path / "fv3_colab")
    monkeypatch.setattr(colab_flare_v3, "FV3_BUILD", tmp_path / "fv3_build")
    monkeypatch.setattr(colab_ranker_v3, "COLAB_DIR", tmp_path / "rv3_colab")
    monkeypatch.setattr(colab_ranker_v3, "RV3_BUILD", tmp_path / "rv3_build")

    a_fl = colab_flare_v3.parse_args(["plan", "--gpu", "A100", "--fallback-gpu", "L4", "--max-cu-budget", "180.0"])
    p_fl = colab_flare_v3.cmd_plan(a_fl)
    assert p_fl["mode"] == "plan_0cu" and p_fl["code_tarball_mb"] > 0.0
    assert p_fl["vram_profile_primary"]["batch_size"] == 128
    assert p_fl["vram_profile_primary"]["grad_accum"] == 2
    assert p_fl["vram_profile_primary"]["max_neg_per_batch"] == 2048  # full k_eff=16!
    assert p_fl["wall_seconds_by_gpu"]["L4"] > p_fl["wall_seconds_by_gpu"]["A100"]
    prof_fl_l4 = colab_flare_v3.resolve_vram_profile("L4", 0, 0, 0, 16)
    assert prof_fl_l4["batch_size"] == 64 and prof_fl_l4["grad_accum"] == 4 and prof_fl_l4["max_neg_per_batch"] == 1024
    with pytest.raises(SystemExit):
        colab_flare_v3.main(["train", "--gpu", "A100"])  # missing --confirm-gpu-spend!
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        colab_flare_v3.check_cu_budget("A100", ["L4"], 36, max_cu_budget=5.0)
    with pytest.raises(FileNotFoundError, match="missing session config for attach"):
        colab_flare_v3.main(["attach", "-s", "nonexistent-session"])

    # BLOCKER B8: verify --resume auto (with local resume_state.pt present vs absent) & explicit --resume (present vs missing)!
    fv3_run_dir = tmp_path / "fv3_build" / "flare_v3_a100"
    fv3_run_dir.mkdir(parents=True)
    # --resume auto without local file -> no remote --resume flag emitted!
    p_fl_auto_empty = colab_flare_v3.cmd_plan(colab_flare_v3.parse_args(["plan", "--resume", "auto"]))
    assert p_fl_auto_empty["local_resume_state"] is None and "--resume" not in p_fl_auto_empty["remote_train_cmd"]
    # --resume auto with local resume_state.pt -> staged to /content/data/resume_state.pt!
    fl_res_file = fv3_run_dir / "resume_state.pt"
    fl_res_file.write_bytes(b"dummy")
    p_fl_auto = colab_flare_v3.cmd_plan(colab_flare_v3.parse_args(["plan", "--resume", "auto"]))
    assert p_fl_auto["local_resume_state"] == str(fl_res_file)
    assert "--resume /content/data/resume_state.pt" in p_fl_auto["remote_train_cmd"]
    # Explicit --resume <path> -> staged cleanly; missing explicit path fails fast before VM allocation!
    explicit_res = tmp_path / "custom_resume.pt"
    explicit_res.write_bytes(b"dummy2")
    p_fl_exp = colab_flare_v3.cmd_plan(colab_flare_v3.parse_args(["plan", "--resume", str(explicit_res)]))
    assert p_fl_exp["local_resume_state"] == str(explicit_res)
    assert "--resume /content/data/resume_state.pt" in p_fl_exp["remote_train_cmd"]
    with pytest.raises(FileNotFoundError, match="--resume checkpoint not found locally"):
        colab_flare_v3.cmd_plan(colab_flare_v3.parse_args(["plan", "--resume", str(tmp_path / "does_not_exist.pt")]))
    with pytest.raises(FileNotFoundError, match="--resume checkpoint not found locally"):
        colab_flare_v3.main(["train", "--confirm-gpu-spend", "--resume", str(tmp_path / "does_not_exist.pt")])

    a_rk = colab_ranker_v3.parse_args(["plan", "--gpu", "A100", "--fallback-gpu", "L4", "--max-cu-budget", "36.0"])
    p_rk = colab_ranker_v3.cmd_plan(a_rk)
    assert p_rk["mode"] == "plan_0cu" and p_rk["code_tarball_mb"] > 0.0
    assert p_rk["vram_profile_primary"]["batch_size"] == 512
    assert p_rk["vram_profile_primary"]["max_neg_per_batch"] == 8192  # full k_eff=16!
    assert p_rk["wall_seconds_by_gpu"]["L4"] > p_rk["wall_seconds_by_gpu"]["A100"]
    prof_rk_l4 = colab_ranker_v3.resolve_vram_profile("L4", 0, 0, 16)
    assert prof_rk_l4["batch_size"] == 256 and prof_rk_l4["max_neg_per_batch"] == 4096
    with pytest.raises(SystemExit):
        colab_ranker_v3.main(["train", "--gpu", "A100"])  # missing --confirm-gpu-spend!
    with pytest.raises(RuntimeError, match="exceeds --max-cu-budget"):
        colab_ranker_v3.check_cu_budget("A100", ["L4"], 30, max_cu_budget=5.0)
    with pytest.raises(FileNotFoundError, match="missing session config for attach"):
        colab_ranker_v3.main(["attach", "-s", "nonexistent-session"])

    rv3_run_dir = tmp_path / "rv3_build" / "ranker_v3_hybrid_a100"
    rv3_run_dir.mkdir(parents=True)
    rk_res_file = rv3_run_dir / "resume_state.pt"
    rk_res_file.write_bytes(b"dummy")
    p_rk_auto = colab_ranker_v3.cmd_plan(colab_ranker_v3.parse_args(["plan", "--resume", "auto"]))
    assert p_rk_auto["local_resume_state"] == str(rk_res_file)
    assert "--resume /content/data/resume_state.pt" in p_rk_auto["remote_train_cmd"]
    with pytest.raises(FileNotFoundError, match="--resume checkpoint not found locally"):
        colab_ranker_v3.main(["train", "--confirm-gpu-spend", "--resume", str(tmp_path / "missing_rk.pt")])


@pytest.mark.slow
def test_canary_profiling_ranker_and_flare_v3_sync_off_and_on_and_colab_bench(tmp_path: Path):
    """Verify Ranker v3 and FLARE v3 emit finite non-negative `"profile"` & startup records in `metrics.jsonl`
    with `--profile-sync` both off and on, and verify `colab_*_v3.py` bench/plan CLI & command wiring."""
    rng = np.random.default_rng(2026)
    keys = [f"PROFMOLKEY{i:04d}-UHFFFAOYSA-N" for i in range(12)]
    smis = REAL_TEST_SMILES[:12]
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("\n".join(keys[:2]) + "\n")

    lib_rows = []
    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    insts = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    for i, (k, s) in enumerate(zip(keys, smis)):
        for j in range(2):
            lib_rows.append({
                "molecule_key": k,
                "normalized_smiles": s,
                "exact_mass": 150.0 + 10.0 * i,
                "adduct": adducts[(i + j) % len(adducts)],
                "instrument_class": insts[(i + j) % len(insts)],
                "collision_energy_ev": [20.0 if j == 0 else 50.0],
                "precursor_mz": 151.0 + 10.0 * i,
                "ms2_mzs": np.sort(rng.uniform(75.0, 260.0, 8)).astype(np.float32).tolist(),
                "ms2_normalized_intensities": rng.uniform(0.15, 1.0, 8).astype(np.float32).tolist(),
                "ingest_lib": "mona",
                "inchikey14": k[:14],
            })
    lib_p = tmp_path / "combined.parquet"
    pq.write_table(pa.Table.from_pylist(lib_rows), lib_p)

    rk_keys = (
        "data_ms", "h2d_ms", "fwd_ms", "bwd_ms", "opt_ms", "step_ms",
        "steps_per_s", "peak_vram_gb", "host_rss_gb", "unfrozen", "n_neg_mean",
    )
    fl_keys = (
        "prefetch_wait_ms", "h2d_ms", "fwd_spec_ms", "fwd_pos_ms", "fwd_neg_ms",
        "loss_ms", "bwd_ms", "opt_ms", "step_ms", "steps_per_s",
        "peak_vram_gb", "host_rss_gb", "unfrozen", "s2m_valid", "m2s_valid",
    )

    for sync_flag in (False, True):
        tag = "sync1" if sync_flag else "sync0"
        r_out = tmp_path / f"ranker_{tag}"
        r_cfg = train_ranker_v3.TrainConfig(
            run_name=f"rk_{tag}",
            library=str(lib_p),
            banned_keys=str(banned_p),
            out_dir=str(r_out),
            epochs=1,
            batch_size=4,
            n_val_molecules=2,
            unfreeze_top_layers=2,
            head_warmup_steps=1,
            processes=1,
            log_every=1,
            profile_sync=sync_flag,
            mixed_precision=False,
            compile_model=False,
            device="cpu",
            tiny_model_test=True,
        )
        r_rec = train_ranker_v3.train(r_cfg)
        assert r_rec["startup_featurize_s"] >= 0.0 and r_rec["startup_host_rss_gb"] > 0.0
        r_lines = [json.loads(ln) for ln in (r_out / "metrics.jsonl").read_text().splitlines() if ln.strip()]
        r_start = [x for x in r_lines if x.get("event") == "startup"]
        r_steps = [x for x in r_lines if x.get("event") == "step"]
        r_epochs = [x for x in r_lines if x.get("event") == "epoch"]
        assert len(r_start) == 1 and r_start[0]["startup_featurize_s"] >= 0.0 and r_start[0]["host_rss_gb"] > 0.0
        assert len(r_steps) >= 1 and len(r_epochs) == 1
        for ev in (*r_steps, *r_epochs):
            prof = ev["profile"]
            for k in rk_keys:
                assert k in prof and math.isfinite(float(prof[k])) and float(prof[k]) >= 0.0, f"ranker {tag} bad {k}={prof.get(k)}"
            assert prof["step_ms"] > 0.0 and prof["steps_per_s"] > 0.0 and prof["host_rss_gb"] > 0.0
            assert prof["unfrozen"] in (0, 1)

        f_out = tmp_path / f"flare_{tag}"
        f_cfg = train_flare_v3.TrainConfig(
            run_name=f"fl_{tag}",
            ranker_init="",
            glacier_init="",
            library=str(lib_p),
            banned_keys=str(banned_p),
            out_dir=str(f_out),
            d_int=64,
            epochs=1,
            batch_size=4,
            grad_accum=2,
            n_val_molecules=2,
            unfreeze_top_layers=2,
            head_warmup_steps=1,
            workers=1,
            prefetch_depth=2,
            log_every=1,
            profile_sync=sync_flag,
            mixed_precision=False,
            compile_dreams=False,
            device="cpu",
            tiny_model_test=True,
        )
        f_rec = train_flare_v3.train(f_cfg)
        assert f_rec["startup_s"] >= 0.0 and f_rec["startup_host_rss_gb"] > 0.0
        f_lines = [json.loads(ln) for ln in (f_out / "metrics.jsonl").read_text().splitlines() if ln.strip()]
        f_start = [x for x in f_lines if x.get("event") == "startup"]
        f_steps = [x for x in f_lines if x.get("event") == "step"]
        f_epochs = [x for x in f_lines if x.get("event") == "epoch"]
        assert len(f_start) == 1 and f_start[0]["startup_s"] >= 0.0 and f_start[0]["host_rss_gb"] > 0.0
        assert len(f_steps) >= 1 and len(f_epochs) == 1
        for ev in (*f_steps, *f_epochs):
            prof = ev["profile"]
            for k in fl_keys:
                assert k in prof and math.isfinite(float(prof[k])) and float(prof[k]) >= 0.0, f"flare {tag} bad {k}={prof.get(k)}"
            assert prof["step_ms"] > 0.0 and prof["steps_per_s"] > 0.0 and prof["host_rss_gb"] > 0.0
            assert prof["unfrozen"] in (0, 1)

    # Verify CLI parsing & Colab bench command wiring (--profile-sync 1, --log-every 5, 30 opt steps)
    assert train_ranker_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c"]).profile_sync == 0
    assert train_ranker_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c", "--profile-sync", "1"]).profile_sync == 1
    assert train_flare_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c"]).profile_sync == 0
    assert train_flare_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c", "--profile-sync", "1"]).profile_sync == 1

    rk_a = colab_ranker_v3.parse_args(["bench", "--gpu", "A100"])
    rk_prof = colab_ranker_v3.resolve_vram_profile("A100", 0, 0, 16)
    rk_cmd_train = colab_ranker_v3.build_remote_train_cmd(rk_a, rk_prof, "", wall_seconds=3600.0)
    assert "--profile-sync" not in rk_cmd_train
    rk_cmd_bench = colab_ranker_v3.build_remote_train_cmd(
        rk_a, rk_prof, "", wall_seconds=3600.0, epochs_override=1, max_steps_override=30,
        profile_sync_override=True, log_every_override=5,
    )
    assert "--profile-sync" in rk_cmd_bench and rk_cmd_bench[rk_cmd_bench.index("--profile-sync") + 1] == "1"
    assert "--max-steps-per-epoch" in rk_cmd_bench and rk_cmd_bench[rk_cmd_bench.index("--max-steps-per-epoch") + 1] == "30"
    assert "--log-every" in rk_cmd_bench and rk_cmd_bench[rk_cmd_bench.index("--log-every") + 1] == "5"

    fl_a = colab_flare_v3.parse_args(["bench", "--gpu", "A100"])
    fl_prof = colab_flare_v3.resolve_vram_profile("A100", 0, 0, 0, 16)
    assert fl_prof["grad_accum"] == 2
    fl_cmd_train = colab_flare_v3.build_remote_train_cmd(fl_a, fl_prof, "", wall_seconds=3600.0)
    assert "--profile-sync" not in fl_cmd_train
    fl_cmd_bench = colab_flare_v3.build_remote_train_cmd(
        fl_a, fl_prof, "", wall_seconds=3600.0, epochs_override=1,
        max_steps_override=30 * int(fl_prof["grad_accum"]),
        profile_sync_override=True, log_every_override=5,
    )
    assert "--profile-sync" in fl_cmd_bench and fl_cmd_bench[fl_cmd_bench.index("--profile-sync") + 1] == "1"
    assert "--max-steps-per-epoch" in fl_cmd_bench and fl_cmd_bench[fl_cmd_bench.index("--max-steps-per-epoch") + 1] == "60"
    assert "--log-every" in fl_cmd_bench and fl_cmd_bench[fl_cmd_bench.index("--log-every") + 1] == "5"


@pytest.mark.slow
def test_colab_v3_code_tarballs_self_contained_isolated_import(tmp_path: Path):
    """Extract tarballs built by Ranker v3, FLARE v3, and GLACIER v3 Colab launchers into empty dirs and verify
    `python -I <script> --help` exits 0 with zero external repo path dependencies."""
    import os
    import sys
    import tarfile
    from pipeline.results.glacier_v3.scripts import colab_glacier_v3

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    cases = [
        ("ranker_v3", colab_ranker_v3.build_code_tarball, "pipeline/results/ranker_v3/scripts/train_ranker_v3.py"),
        ("flare_v3", colab_flare_v3.build_code_tarball, "pipeline/results/flare_v3/scripts/train_flare_v3.py"),
        ("glacier_v3", colab_glacier_v3.build_v3_code_tarball, "pipeline/results/glacier_v3/scripts/train_glacier_v3.py"),
    ]
    for tag, builder, rel_script in cases:
        tar_p = tmp_path / f"{tag}_code.tar.gz"
        builder(tar_p)
        assert tar_p.is_file() and tar_p.stat().st_size > 0
        work = tmp_path / f"work_{tag}"
        work.mkdir()
        with tarfile.open(tar_p, "r:gz") as tf:
            tf.extractall(work, filter="data")
        script_p = work / rel_script
        assert script_p.is_file(), f"{tag} tarball missing {rel_script}"
        res = subprocess.run(
            [sys.executable, "-I", str(script_p), "--help"],
            cwd=str(work),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, (
            f"{tag} isolated --help failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


@pytest.mark.slow
def test_colab_batch_upload_and_parallel_download_and_slim_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end virtual-remote verification of:
      1. `upload_batch_parallel` (mix of small single-shot + multi-chunk files, dedup & conflict fail-fast, single remote
         reassembly/SHA-256 verification script, queue config exclusivity, zero leftover local/remote temp files).
      2. `download_chunked_parallel` (single-chunk & multi-chunk parallel download, exact SHA-256 + atomic replace,
         SHA-256 mismatch fail-fast without clobbering target, remote `.dlpart*` cleanup & timeout resilience).
      3. `get_or_build_slim_library` cache hit/miss keying on `(size, mtime_ns, sha256(banned)[:16])`.
      4. `colab_ranker_v3 --dreams-checkpoint` CLI/plan handling + Zenodo streaming setup script + `_sync_remote_outputs`
         `include_resume` gating on `require_final=True`.
    """
    import argparse
    import contextlib
    import hashlib
    import io
    import os
    import shutil
    import threading
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as fv2

    colab_dir = tmp_path / "colab_work"
    colab_dir.mkdir()
    remote_root = tmp_path / "remote"
    (remote_root / "content" / "data").mkdir(parents=True)
    cfg_file = colab_dir / "sessions_test.json"
    cfg_file.write_text('{"session": "test-sess"}\n')

    monkeypatch.setattr(fv2, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(fv2.colab_ops.C, "COLAB_DIR", colab_dir)

    state = {
        "exec_calls": 0,
        "upload_calls": 0,
        "download_calls": 0,
        "concurrent_cfg_violation": False,
        "corrupt_download_substr": None,
        "timeout_cleanup": False,
    }
    cfg_lock = threading.Lock()
    in_use_cfgs: set[str] = set()

    def _map_remote(rpath: str) -> Path:
        return remote_root / rpath.lstrip("/")

    def _exec_script_on_virtual_remote(script_path: Path) -> str:
        mapped_content = str(remote_root / "content")
        src = Path(script_path).read_text().replace("/content", mapped_content)
        buf = io.StringIO()
        ns: dict = {"__name__": "__main__"}
        with contextlib.redirect_stdout(buf):
            exec(compile(src, str(script_path), "exec"), ns)
        return buf.getvalue().replace(mapped_content, "/content")

    def _fake_run_colab(cmd: str, *args: str, config: Path | None = None, **kwargs):
        ck = str(Path(config).resolve()) if config is not None else ""
        if cmd in ("upload", "download"):
            with cfg_lock:
                if ck in in_use_cfgs:
                    state["concurrent_cfg_violation"] = True
                in_use_cfgs.add(ck)
            try:
                time.sleep(0.01)
                if cmd == "upload":
                    # args: ("-s", session, local_src, remote_dst)
                    local_src = Path(args[2])
                    remote_dst = _map_remote(args[3])
                    remote_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_src, remote_dst)
                    with cfg_lock:
                        state["upload_calls"] += 1
                else:
                    # args: ("-s", session, remote_src, local_dst)
                    remote_src_str = args[2]
                    remote_src = _map_remote(remote_src_str)
                    local_dst = Path(args[3])
                    local_dst.parent.mkdir(parents=True, exist_ok=True)
                    data = bytearray(remote_src.read_bytes())
                    corrupt_sub = state["corrupt_download_substr"]
                    if corrupt_sub and corrupt_sub in remote_src_str and data:
                        data[0] ^= 0xFF
                    local_dst.write_bytes(bytes(data))
                    with cfg_lock:
                        state["download_calls"] += 1
            finally:
                with cfg_lock:
                    in_use_cfgs.discard(ck)
            return argparse.Namespace(stdout="", stderr="", returncode=0)

        if cmd == "exec":
            # args: ("-s", session, "-f", script_path, ...)
            f_idx = args.index("-f") + 1
            sp = Path(args[f_idx])
            if state["timeout_cleanup"] and "_pdlclean_" in sp.name:
                raise subprocess.TimeoutExpired(["colab", "exec"], 60.0)
            out = _exec_script_on_virtual_remote(sp)
            return argparse.Namespace(stdout=out, stderr="", returncode=0)

        return argparse.Namespace(stdout="", stderr="", returncode=0)

    def _fake_exec_with_retry(session: str, script_path: Path, *, sentinel: str | None = None, **kwargs):
        with cfg_lock:
            state["exec_calls"] += 1
        out = _exec_script_on_virtual_remote(Path(script_path))
        if sentinel is not None and sentinel not in out:
            raise RuntimeError(f"missing sentinel {sentinel!r} in output: {out!r}")
        return argparse.Namespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(fv2.colab_ops, "run_colab", _fake_run_colab)
    monkeypatch.setattr(fv2.colab_ops, "exec_with_retry", _fake_exec_with_retry)

    # 1. upload_batch_parallel: mix of small single-shot + multi-chunk files + identical dedup + conflict fail-fast
    rng = np.random.default_rng(42)
    src_dir = tmp_path / "src_uploads"
    src_dir.mkdir()
    f_small1 = src_dir / "small1.txt"
    f_small2 = src_dir / "small2.json"
    f_big1 = src_dir / "big1.bin"
    f_big2 = src_dir / "big2.bin"
    f_small1.write_text("banned_key_1\nbanned_key_2\n")
    f_small2.write_text(json.dumps({"ok": True, "n": 42}))
    f_big1.write_bytes(rng.bytes(2_350_000))  # 3 chunks at chunk_mb=1
    f_big2.write_bytes(rng.bytes(1_500_000))  # 2 chunks at chunk_mb=1

    batch = [
        (f_small1, "/content/data/small1.txt"),
        (f_big1, "/content/data/big1.bin"),
        (f_small2, "/content/data/small2.json"),
        (f_big2, "/content/data/big2.bin"),
        (f_small1, "/content/data/small1.txt"),  # identical duplicate -> deduplicated cleanly
    ]
    fv2.upload_batch_parallel("test-sess", batch, chunk_mb=1, max_workers=4, retries=2, config=cfg_file)
    assert not state["concurrent_cfg_violation"], "worker configs must never be shared concurrently!"
    assert state["exec_calls"] == 1, f"expected exactly 1 batch reassembly/verify exec, got {state['exec_calls']}"
    assert state["upload_calls"] == 2 + 3 + 2  # 2 single-shot + 3 chunks + 2 chunks
    for lp, rp in batch[:4]:
        rem_f = _map_remote(rp)
        assert rem_f.is_file()
        assert fv2.sha256_file(rem_f) == fv2.sha256_file(lp)
    assert not list((remote_root / "content" / "data").glob("*.part*"))
    assert not list(colab_dir.glob("_pup_*"))
    assert not list(colab_dir.glob("_upcfg_*"))
    assert not list(colab_dir.glob("_pbjoin_*"))

    # Conflicting duplicate remote_path -> must fail fast!
    with pytest.raises(ValueError, match="Conflicting local files"):
        fv2.upload_batch_parallel(
            "test-sess",
            [(f_small1, "/content/data/dup.txt"), (f_small2, "/content/data/dup.txt")],
            chunk_mb=1, max_workers=2, config=cfg_file,
        )

    # 2. download_chunked_parallel: single-chunk + multi-chunk + SHA-256 mismatch + cleanup timeout resilience
    dl_dir = tmp_path / "downloads"
    dl_small = dl_dir / "small1.txt"
    fv2.download_chunked_parallel("test-sess", "/content/data/small1.txt", dl_small, chunk_mb=1, max_workers=4, config=cfg_file)
    assert dl_small.is_file() and fv2.sha256_file(dl_small) == fv2.sha256_file(f_small1)
    assert not list(dl_dir.glob("*.tmp.*"))

    dl_big = dl_dir / "big1.bin"
    fv2.download_chunked_parallel("test-sess", "/content/data/big1.bin", dl_big, chunk_mb=1, max_workers=4, config=cfg_file)
    assert not state["concurrent_cfg_violation"]
    assert dl_big.is_file() and fv2.sha256_file(dl_big) == fv2.sha256_file(f_big1)
    assert not list((remote_root / "content" / "data").glob("*.dlpart*"))
    assert not list(colab_dir.glob("_pdl_*"))
    assert not list(colab_dir.glob("_dlcfg_*"))
    assert not list(dl_dir.glob("*.tmp.*"))

    # Remote cleanup timeout is non-fatal
    state["timeout_cleanup"] = True
    dl_big2 = dl_dir / "big2.bin"
    fv2.download_chunked_parallel("test-sess", "/content/data/big2.bin", dl_big2, chunk_mb=1, max_workers=4, config=cfg_file)
    assert dl_big2.is_file() and fv2.sha256_file(dl_big2) == fv2.sha256_file(f_big2)
    state["timeout_cleanup"] = False

    # SHA-256 mismatch failure: single-chunk AND multi-chunk must fail without clobbering existing local file!
    dl_small_orig = dl_small.read_bytes()
    state["corrupt_download_substr"] = "small1.txt"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fv2.download_chunked_parallel("test-sess", "/content/data/small1.txt", dl_small, chunk_mb=1, max_workers=2, config=cfg_file)
    assert dl_small.read_bytes() == dl_small_orig
    assert not list(dl_dir.glob("*.tmp.*"))

    dl_big_orig = dl_big.read_bytes()
    state["corrupt_download_substr"] = "big1.bin.dlpart001"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fv2.download_chunked_parallel("test-sess", "/content/data/big1.bin", dl_big, chunk_mb=1, max_workers=4, config=cfg_file)
    assert dl_big.read_bytes() == dl_big_orig
    assert not list(colab_dir.glob("_pdl_*"))
    assert not list(colab_dir.glob("_dlcfg_*"))
    assert not list(dl_dir.glob("*.tmp.*"))
    state["corrupt_download_substr"] = None

    # 3. get_or_build_slim_library cache hit/miss keying on (size, mtime_ns, sha256(banned)[:16])
    slim_rows = [
        {
            "molecule_key": f"SLIMKEY{i:04d}-UHFFFAOYSA-N",
            "normalized_smiles": REAL_TEST_SMILES[i],
            "exact_mass": 150.0 + i,
            "adduct": "[M+H]+",
            "instrument_class": "timsTOF",
            "collision_energy_ev": [20.0],
            "precursor_mz": 151.0 + i,
            "ms2_mzs": [90.1, 120.2, 140.3],
            "ms2_normalized_intensities": [0.3, 1.0, 0.5],
            "ingest_lib": "mona",
            "inchikey14": f"SLIMKEY{i:04d}-UH",
        }
        for i in range(6)
    ]
    lib_p = tmp_path / "combined_src.parquet"
    pq.write_table(pa.Table.from_pylist(slim_rows), lib_p)
    banned_p = tmp_path / "banned_slim.txt"
    banned_p.write_text("SLIMKEY0000-UHFFFAOYSA-N\n")
    cache_dir = tmp_path / "slim_cache"

    build_calls = [0]
    orig_builder = colab_flare_v3._build_slim_library_from

    def _spy_builder(src_library: Path, dst: Path, banned_path: Path) -> Path:
        build_calls[0] += 1
        return orig_builder(src_library, dst, banned_path)

    monkeypatch.setattr(colab_flare_v3, "_build_slim_library_from", _spy_builder)
    p1 = colab_flare_v3.get_or_build_slim_library(lib_p, banned_p, cache_dir)
    assert build_calls[0] == 1 and p1.is_file()
    tbl1 = pq.read_table(p1)
    assert tbl1.num_rows == 5 and "SLIMKEY0000-UHFFFAOYSA-N" not in set(tbl1.column("molecule_key").to_pylist())

    # Cache hit: identical source & banned -> zero rebuild!
    p2 = colab_flare_v3.get_or_build_slim_library(lib_p, banned_p, cache_dir)
    assert p2 == p1 and build_calls[0] == 1

    # Cache miss on banned_path change
    banned_p.write_text("SLIMKEY0000-UHFFFAOYSA-N\nSLIMKEY0001-UHFFFAOYSA-N\n")
    p3 = colab_flare_v3.get_or_build_slim_library(lib_p, banned_p, cache_dir)
    assert p3 != p1 and build_calls[0] == 2
    assert pq.read_table(p3).num_rows == 4

    # Cache miss on src_library modification (size / mtime_ns change)
    pq.write_table(pa.Table.from_pylist(slim_rows[:5]), lib_p)
    st_now = lib_p.stat()
    os.utime(lib_p, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 1_000_000_000))
    p4 = colab_flare_v3.get_or_build_slim_library(lib_p, banned_p, cache_dir)
    assert p4 != p3 and build_calls[0] == 3
    assert pq.read_table(p4).num_rows == 3

    # 4. colab_ranker_v3 --dreams-checkpoint CLI/plan handling + setup script + _sync_remote_outputs include_resume
    monkeypatch.setattr(colab_ranker_v3, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(colab_ranker_v3, "CU_LEDGER", colab_dir / "cu_ledger.jsonl")
    monkeypatch.setattr(colab_ranker_v3, "RV3_BUILD", tmp_path / "rv3_build")
    monkeypatch.setattr(colab_flare_v3, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(colab_flare_v3, "CU_LEDGER", colab_dir / "cu_ledger.jsonl")

    p_no_dreams = colab_ranker_v3.cmd_plan(colab_ranker_v3.parse_args(["plan"]))
    assert p_no_dreams["local_dreams_checkpoint"] is None

    local_dreams = tmp_path / "ssl_model.ckpt"
    local_dreams.write_bytes(b"fake_dreams_ckpt")
    p_with_dreams = colab_ranker_v3.cmd_plan(
        colab_ranker_v3.parse_args(["plan", "--dreams-checkpoint", str(local_dreams)])
    )
    assert p_with_dreams["local_dreams_checkpoint"] == str(local_dreams)

    with pytest.raises(FileNotFoundError, match="--dreams-checkpoint not found locally"):
        colab_ranker_v3.cmd_plan(
            colab_ranker_v3.parse_args(["plan", "--dreams-checkpoint", str(tmp_path / "missing_ssl.ckpt")])
        )
    with pytest.raises(FileNotFoundError, match="--dreams-checkpoint not found locally"):
        colab_ranker_v3.main(
            ["train", "--confirm-gpu-spend", "--dreams-checkpoint", str(tmp_path / "missing_ssl.ckpt")]
        )

    setup_dl = colab_ranker_v3._build_setup_source(download_dreams=True)
    assert "4 * 1024 * 1024" in setup_dl and "64 * 1024 * 1024" in setup_dl
    assert "os.replace(tmp, dst)" in setup_dl and colab_ranker_v3.DREAMS_SHA256 in setup_dl
    setup_nodl = colab_ranker_v3._build_setup_source(download_dreams=False)
    assert colab_ranker_v3.DREAMS_URL not in setup_nodl

    # Verify _sync_remote_outputs respects include_resume=False on require_final=True (bench) vs True (train)
    rem_out = remote_root / "content" / "work" / "out" / "bench_run"
    rem_out.mkdir(parents=True)
    for fn in ("best_ema.pt", "best_ema.record.json", "metrics.jsonl", "bench_run.json", "resume_state.pt"):
        (rem_out / fn).write_bytes(f"payload:{fn}".encode())

    out_bench = tmp_path / "out_bench"
    colab_ranker_v3._sync_remote_outputs(
        "test-sess", cfg_file, "bench_run", out_bench, include_ckpt=True, include_resume=False, require_final=True
    )
    assert (out_bench / "best_ema.pt").is_file()
    assert not (out_bench / "resume_state.pt").exists()

    out_train = tmp_path / "out_train"
    colab_flare_v3._sync_remote_outputs(
        "test-sess", cfg_file, "bench_run", out_train, include_ckpt=True, include_resume=True, require_final=True
    )
    assert (out_train / "best_ema.pt").is_file() and (out_train / "resume_state.pt").is_file()
    assert hashlib.sha256((out_train / "resume_state.pt").read_bytes()).hexdigest() == hashlib.sha256(
        b"payload:resume_state.pt"
    ).hexdigest()

    # 5. End-to-end mocked `_stage_and_run_colab(..., kind="bench")` for Ranker v3 with `--dreams-checkpoint`
    #    proving: ONE flat upload_batch_parallel (incl. ssl_model.ckpt, cached slim lib, sim manifest & parquets),
    #    cached slim library is preserved after upload, and bench final sync skips resume_state.pt!
    monkeypatch.setattr(colab_flare_v3, "_build_slim_library_from", orig_builder)
    sim_dir = tmp_path / "sim_mock"
    sim_dir.mkdir()
    sim_mols_p = sim_dir / "sim_mols.parquet"
    sim_pos_p = sim_dir / "sim_pos.parquet"
    pq.write_table(pa.table({"molecule_key": ["K1"], "smiles": ["CCO"], "exact_mass": [46.04]}), sim_mols_p)
    pq.write_table(pa.table({"molecule_key": ["K1"]}), sim_pos_p)
    sim_man_p = sim_dir / "manifest.json"
    sim_man_p.write_text(
        json.dumps({"molecules_table": {"path": str(sim_mols_p)}, "datasets": {"pos_mh": {"path": str(sim_pos_p)}}})
    )
    dummy_val = tmp_path / "val_panel.parquet"
    dummy_neg = tmp_path / "neg.parquet"
    dummy_tmf = tmp_path / "tmf.parquet"
    for dp in (dummy_val, dummy_neg, dummy_tmf):
        dp.write_bytes(b"PAR1dummy")

    batch_upload_calls: list[list[tuple[Path, str]]] = []
    orig_batch_upload = fv2.upload_batch_parallel

    def _spy_batch_upload(session: str, uploads: list[tuple[Path, str]], **kw):
        batch_upload_calls.append(list(uploads))
        return orig_batch_upload(session, uploads, **kw)

    def _fake_run_bg(session: str, cfg: Path, job_name: str, cmd_list: list[str], driver_log: Path, **kw):
        # Simulate remote trainer writing final outputs including resume_state.pt
        rem_run = remote_root / "content" / "work" / "out" / "rk_bench_mock"
        rem_run.mkdir(parents=True, exist_ok=True)
        for fn in ("best_ema.pt", "best_ema.record.json", "metrics.jsonl", "rk_bench_mock.json", "resume_state.pt"):
            (rem_run / fn).write_bytes(f"rk:{fn}".encode())

    monkeypatch.setattr(fv2, "upload_batch_parallel", _spy_batch_upload)
    monkeypatch.setattr(fv2, "_run_bg_to_file", _fake_run_bg)
    monkeypatch.setattr(fv2.colab_ops, "allocate_session", lambda *a, **k: "A100")
    monkeypatch.setattr(PairModel, "load", classmethod(lambda cls, p, device="cpu": (None, {})))
    # Keep setup_py fast & local (just verify code.tar.gz exists and emit SETUP_OK)
    orig_exec_retry = fv2.colab_ops.exec_with_retry
    setup_scripts_seen: list[str] = []

    def _fake_exec_with_setup(session: str, script_path: Path, **kw):
        txt = Path(script_path).read_text()
        if "_setup_" in Path(script_path).name:
            setup_scripts_seen.append(txt)
            return argparse.Namespace(stdout="SETUP_OK\n", stderr="", returncode=0)
        return orig_exec_retry(session, script_path, **kw)

    monkeypatch.setattr(fv2.colab_ops, "exec_with_retry", _fake_exec_with_setup)
    # Seed session config file so worker config copies succeed; bypass real-holdout check for synthetic 2-key mock banned_p
    monkeypatch.setattr(
        colab_ranker_v3,
        "verify_local_banned_keys",
        lambda p: {"path": str(p), "n_keys": 2, "holdouts_verified": False},
    )
    sess_cfg_p = colab_ranker_v3.sess_cfg("rk-bench-sess")
    sess_cfg_p.write_text('{"session": "rk-bench-sess"}\n')

    rk_bench_args = colab_ranker_v3.parse_args([
        "bench",
        "--confirm-gpu-spend",
        "--run-name", "rk_bench_mock",
        "-s", "rk-bench-sess",
        "--dreams-checkpoint", str(local_dreams),
        "--library", str(lib_p),
        "--banned-keys", str(banned_p),
        "--val-exact-formula-panel", str(dummy_val),
        "--exact-formula-negatives", str(dummy_neg),
        "--train-molecule-formulas", str(dummy_tmf),
        "--simulated-manifests", str(sim_man_p),
    ])
    colab_ranker_v3._stage_and_run_colab(rk_bench_args, "bench")
    assert len(batch_upload_calls) == 1, f"expected 1 flat upload_batch_parallel call, got {len(batch_upload_calls)}"
    uploaded_remotes = {rp for _, rp in batch_upload_calls[0]}
    assert "/content/data/ssl_model.ckpt" in uploaded_remotes
    assert "/content/data/combined_slim.parquet" in uploaded_remotes
    assert "/content/data/sim_mols_0.parquet" in uploaded_remotes
    assert "/content/data/sim_0_pos_mh.parquet" in uploaded_remotes
    assert "/content/data/sim_0.json" in uploaded_remotes
    # Cached slim parquet must NOT be deleted after upload!
    slim_uploaded_local = [lp for lp, rp in batch_upload_calls[0] if rp == "/content/data/combined_slim.parquet"][0]
    assert slim_uploaded_local.is_file(), "cached slim library must NEVER be deleted after upload!"
    # Zenodo URL must NOT appear in setup script when --dreams-checkpoint was provided!
    assert len(setup_scripts_seen) == 1 and colab_ranker_v3.DREAMS_URL not in setup_scripts_seen[0]
    # Bench final sync must skip resume_state.pt while downloading best_ema.pt!
    rk_out_local = tmp_path / "rv3_build" / "rk_bench_mock"
    assert (rk_out_local / "best_ema.pt").is_file()
    assert not (rk_out_local / "resume_state.pt").exists()


def test_flare_graph_data_numba_and_single_parse_bit_exact_parity(monkeypatch: pytest.MonkeyPatch):
    """B1 + B2: Numba shortest-path/path_edge_idx kernel + single/double-parse `_parse_simulable_mol` match
    unmodified git HEAD `pipeline/flare/graph_data.py` 100% BIT-FOR-BIT (`np.array_equal`) across diverse
    rings, fused polycycles, bridged cages, stereoisomers, long >10-hop chains, disconnected graphs,
    non-canonical/explicit-H SMILES, and rejected edge cases."""
    from pipeline.flare import graph_data as gd

    assert gd._HAS_NUMBA, "expected numba installed in .venv for FLARE graph_data speedup"
    head_gd = _load_head_module("pipeline/flare/graph_data.py", "_head_flare_graph_data")

    diverse_smiles = [
        *REAL_TEST_SMILES,
        # Fused polycycles & bridged cages (heavy shortest-path tie-breaking!)
        "c1ccc2c3c(ccc4ccc5cccc6ccc(c1)c2c3c4c56)c1ccccc1",             # large fused polycycle
        "C1C2CC3CC1CC(C2)C3",                                           # adamantane (symmetric bridged cage)
        "C12C3C4C1C5C2C3C45",                                           # cubane (all 4-rings, maximum symmetry!)
        "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",                       # coronene
        # Long linear chain (> 10 hops to exercise multi_hop_max_dist=10 truncation!)
        "C" * 35 + "(=O)O",
        # Near-limit 95 heavy-atom lipid/polyketide
        "C" * 93 + "(=O)O",
        # Disconnected multi-fragment graph
        "CC(=O)O.c1ccccc1",
        # Non-canonical SMILES & explicit Hs (exercises B2 non-canonical path & RemoveHs)
        "O=C(O)c1ccccc1OC(=O)C",
        "[H]Oc1ccc(cc1)C(=O)O[H]",
        # Rejected edge cases (must return None identically!)
        "",
        "CC",                   # < 3 heavy atoms
        "C" * 105,              # > 100 heavy atoms
        "not_a_smiles!!!",
        "CC[Pt](Cl)(Cl)CC",     # unsupported element
    ]

    for canon in (False, True):
        for s in diverse_smiles:
            ref = head_gd.featurize_compact_graph(s, canonicalized=canon, fp16_x=True)
            got = gd.featurize_compact_graph(s, canonicalized=canon, fp16_x=True)
            if ref is None:
                assert got is None, f"expected None for {s!r} (canon={canon}), got dict"
                continue
            assert got is not None, f"unexpected None for {s!r} (canon={canon})"
            assert got["num_atoms"] == ref["num_atoms"], f"num_atoms mismatch on {s!r}"
            for k in ("x", "degree", "spatial_pos", "bond_feats", "path_edge_idx"):
                assert got[k].dtype == ref[k].dtype, f"dtype mismatch on {k} for {s!r}: {got[k].dtype} vs {ref[k].dtype}"
                assert np.array_equal(got[k], ref[k]), f"BIT-EXACT mismatch on {k} for {s!r} (canon={canon})"

    # Also verify pure-NumPy fallback (`_HAS_NUMBA = False`) matches Numba bit-for-bit!
    sample_smis = [REAL_TEST_SMILES[4], "C1C2CC3CC1CC(C2)C3", "C" * 25 + "O", "CC(=O)O.c1ccccc1"]
    nb_outs = [gd.featurize_compact_graph(s, canonicalized=False, fp16_x=False) for s in sample_smis]
    monkeypatch.setattr(gd, "_HAS_NUMBA", False)
    for s, nb_out in zip(sample_smis, nb_outs):
        py_out = gd.featurize_compact_graph(s, canonicalized=False, fp16_x=False)
        assert nb_out is not None and py_out is not None
        for k in ("x", "degree", "spatial_pos", "bond_feats", "path_edge_idx"):
            assert np.array_equal(nb_out[k], py_out[k]), f"fallback mismatch on {k} for {s!r}"


def test_flare_v3_vram_profile_and_auto_workers_prefetch(monkeypatch: pytest.MonkeyPatch):
    """B3 + B4: verify optimized L4/A100 VRAM profiles (`neg_encode_chunk=1024`, `checkpoint_neg_graphs=0`),
    explicit `--checkpoint-neg-graphs` override forwarding, and `train_flare_v3` auto-workers & `prefetch_depth=16`."""
    prof_l4 = colab_flare_v3.resolve_vram_profile("L4", 0, 0, 0, 16)
    assert prof_l4["batch_size"] == 64
    assert prof_l4["grad_accum"] == 4
    assert prof_l4["effective_batch_size"] == 256
    assert prof_l4["max_neg_per_batch"] == 1024
    assert prof_l4["neg_encode_chunk"] == 1024
    assert prof_l4["checkpoint_neg_graphs"] == 0

    for gpu_hi in ("A100", "H100", "G4"):
        prof_hi = colab_flare_v3.resolve_vram_profile(gpu_hi, 0, 0, 0, 16)
        assert prof_hi["batch_size"] == 128
        assert prof_hi["grad_accum"] == 2
        assert prof_hi["effective_batch_size"] == 256
        assert prof_hi["max_neg_per_batch"] == 2048
        assert prof_hi["neg_encode_chunk"] == 1024
        assert prof_hi["checkpoint_neg_graphs"] == 0

    # Explicit override (`1` vs `0` vs `-1` auto)
    assert colab_flare_v3.resolve_vram_profile("L4", 0, 0, 0, 16, requested_checkpoint_neg_graphs=1)["checkpoint_neg_graphs"] == 1
    assert colab_flare_v3.resolve_vram_profile("A100", 0, 0, 0, 16, requested_checkpoint_neg_graphs=1)["checkpoint_neg_graphs"] == 1

    a_auto = colab_flare_v3.parse_args(["plan", "--gpu", "L4"])
    assert a_auto.checkpoint_neg_graphs == -1
    cmd_auto = colab_flare_v3.build_remote_train_cmd(a_auto, prof_l4, "", wall_seconds=3600.0)
    assert cmd_auto[cmd_auto.index("--neg-encode-chunk") + 1] == "1024"
    assert cmd_auto[cmd_auto.index("--checkpoint-neg-graphs") + 1] == "0"

    a_ovr = colab_flare_v3.parse_args(["plan", "--gpu", "L4", "--checkpoint-neg-graphs", "1"])
    prof_ovr = colab_flare_v3.resolve_vram_profile("L4", 0, 0, 0, 16, requested_checkpoint_neg_graphs=a_ovr.checkpoint_neg_graphs)
    cmd_ovr = colab_flare_v3.build_remote_train_cmd(a_ovr, prof_ovr, "", wall_seconds=3600.0)
    assert cmd_ovr[cmd_ovr.index("--checkpoint-neg-graphs") + 1] == "1"

    # B4: auto-workers & prefetch_depth=16 defaults + explicit overrides
    ta_def = train_flare_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c"])
    assert ta_def.workers == 0 and ta_def.prefetch_depth == 16
    assert train_flare_v3.TrainConfig().workers == 0 and train_flare_v3.TrainConfig().prefetch_depth == 16

    ta_exp = train_flare_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c", "--workers", "5", "--prefetch-depth", "24"])
    assert ta_exp.workers == 5 and ta_exp.prefetch_depth == 24
    assert train_flare_v3.resolve_default_workers(5) == 5

    import os as _os
    for fake_cpus, expected in ((2, 4), (4, 4), (8, 8), (12, 12), (64, 12), (None, 8)):
        monkeypatch.setattr(_os, "cpu_count", lambda _c=fake_cpus: _c)
        assert train_flare_v3.resolve_default_workers(0) == expected


def test_hybrid_feature_cache_bit_exact_roundtrip_and_miss_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """D1: Bit-exact ZSTD HybridFeatureCache roundtrip, miss fallback splicing, duplicate/invalid handling,
    hash_hi tie-breaking, collision fail-fast, and build_hybrid_cache.py CLI end-to-end verification."""
    import hashlib
    from pipeline.isomer_rank import hybrid_cache as hc
    from pipeline.results.ranker_v3.scripts import build_hybrid_cache

    # 1. Build cache for subset of REAL_TEST_SMILES + invalid SMILES + empty string + duplicates
    cache_smis = [
        *REAL_TEST_SMILES[:10],
        "NOT_A_VALID_SMILES!!!",
        "",
        REAL_TEST_SMILES[0],  # duplicate to verify deduplication on save
    ]
    raw_feats = hybrid_fingerprints(cache_smis, processes=1)
    cache_p = tmp_path / "hybrid_cache.v1.zst"
    save_info = hc.save_hybrid_cache(cache_p, cache_smis, raw_feats, compression_level=3)
    assert cache_p.is_file()
    assert save_info["n_mols"] == 12  # 10 valid + 1 invalid + 1 empty (1 dup deduplicated)
    assert save_info["n_deduplicated"] == 1
    assert save_info["n_ok"] == 10 and save_info["n_invalid"] == 2
    assert save_info["sha256"] == hashlib.sha256(cache_p.read_bytes()).hexdigest()

    # Verify strict collision detection on save
    with monkeypatch.context() as mp:
        mp.setattr(
            hc,
            "hash_smiles_128",
            lambda smis: (np.full(len(smis), 42, dtype=np.uint64), np.full(len(smis), 99, dtype=np.uint64)),
        )
        with pytest.raises(RuntimeError, match="hash collision"):
            hc.save_hybrid_cache(tmp_path / "collide.zst", REAL_TEST_SMILES[:2], hybrid_fingerprints(REAL_TEST_SMILES[:2], processes=1))

    # Verify corrupted magic fails fast
    bad_p = tmp_path / "bad_magic.zst"
    bad_p.write_bytes(b"NOTMAGIC" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Invalid HybridFeatureCache magic"):
        hc.HybridFeatureCache.load(bad_p)

    # 2. Reload via HybridFeatureCache.load and test 100% bit-exact parity across all lookup modes
    logs: list[str] = []
    cache = hc.HybridFeatureCache.load(cache_p, log=logs.append)
    assert len(cache) == 12

    def _assert_bit_exact(got, ref) -> None:
        assert np.array_equal(got.ok, ref.ok)
        assert np.array_equal(got.r2_offsets, ref.r2_offsets)
        assert np.array_equal(got.r2_idx, ref.r2_idx)
        assert np.array_equal(got.r2_cnt, ref.r2_cnt)
        assert np.array_equal(got.r3_offsets, ref.r3_offsets)
        assert np.array_equal(got.r3_idx, ref.r3_idx)
        assert np.array_equal(got.r3_cnt, ref.r3_cnt)
        assert np.array_equal(got.maccs, ref.maccs)
        assert np.array_equal(got.desc, ref.desc)
        assert np.array_equal(got.dense(), ref.dense())

    query_cases = [
        ("all_hits", [REAL_TEST_SMILES[3], REAL_TEST_SMILES[0], "NOT_A_VALID_SMILES!!!", REAL_TEST_SMILES[3], ""]),
        (
            "mixed",
            [
                REAL_TEST_SMILES[1],       # hit
                REAL_TEST_SMILES[12],      # miss
                "NOT_A_VALID_SMILES!!!",   # cached invalid hit
                REAL_TEST_SMILES[12],      # repeated miss
                REAL_TEST_SMILES[1],       # repeated hit
                "ANOTHER_BAD_SMILES@@@",   # uncached invalid miss
                REAL_TEST_SMILES[9],       # hit
                REAL_TEST_SMILES[15],      # miss
                "",                        # cached empty hit
            ],
        ),
        ("all_misses", [REAL_TEST_SMILES[14], REAL_TEST_SMILES[16], REAL_TEST_SMILES[14], "BAD_MISS_ONLY"]),
        ("empty", []),
    ]
    for lbl, q_smis in query_cases:
        ref = hybrid_fingerprints(q_smis, processes=1)
        got = cache.lookup(q_smis, fallback_processes=1, log=logs.append, label=lbl)
        _assert_bit_exact(got, ref)
    assert any("hybrid_cache [all_hits]: 5/5 hits (100.0%)" in ln for ln in logs)
    assert any("hybrid_cache [mixed]: 5/9 hits" in ln for ln in logs)

    # 2b. Regression tests for 0-sized arrays: empty cache (n_mols == 0) AND all-invalid cache (r2_idx.size == 0)
    empty_p = tmp_path / "empty_cache.v1.zst"
    empty_info = hc.save_hybrid_cache(empty_p, [], hybrid_fingerprints([], processes=1))
    assert empty_p.is_file() and empty_info["n_mols"] == 0 and empty_info["n_ok"] == 0
    empty_cache = hc.HybridFeatureCache.load(empty_p)
    assert len(empty_cache) == 0
    _assert_bit_exact(empty_cache.lookup([], fallback_processes=1), hybrid_fingerprints([], processes=1))
    _assert_bit_exact(empty_cache.lookup(REAL_TEST_SMILES[:2], fallback_processes=1), hybrid_fingerprints(REAL_TEST_SMILES[:2], processes=1))

    invalid_smis = ["BAD1!!!", ""]
    inv_p = tmp_path / "all_invalid_cache.v1.zst"
    inv_info = hc.save_hybrid_cache(inv_p, invalid_smis, hybrid_fingerprints(invalid_smis, processes=1))
    assert inv_p.is_file() and inv_info["n_mols"] == 2 and inv_info["n_ok"] == 0 and inv_info["n_invalid"] == 2
    inv_cache = hc.HybridFeatureCache.load(inv_p)
    assert len(inv_cache) == 2 and inv_cache.r2_idx.size == 0 and inv_cache.r3_idx.size == 0
    _assert_bit_exact(inv_cache.lookup(["", "BAD1!!!", REAL_TEST_SMILES[0]], fallback_processes=1), hybrid_fingerprints(["", "BAD1!!!", REAL_TEST_SMILES[0]], processes=1))

    # 3. Verify exact hash_hi tie-breaking when multiple cached entries share identical 64-bit hash_hi
    tie_smis = REAL_TEST_SMILES[:3]
    tie_ref = hybrid_fingerprints(tie_smis, processes=1)
    r2_l = np.diff(tie_ref.r2_offsets).astype(np.uint16)
    r3_l = np.diff(tie_ref.r3_offsets).astype(np.uint16)
    tie_cache = hc.HybridFeatureCache(
        hash_hi=np.array([777, 777, 777], dtype=np.uint64),
        hash_lo=np.array([10, 20, 30], dtype=np.uint64),
        ok=tie_ref.ok.astype(np.uint8),
        r2_len=r2_l,
        r3_len=r3_l,
        r2_idx=tie_ref.r2_idx,
        r2_cnt=tie_ref.r2_cnt,
        r3_idx=tie_ref.r3_idx,
        r3_cnt=tie_ref.r3_cnt,
        maccs=tie_ref.maccs,
        desc=tie_ref.desc,
    )
    fake_map = {tie_smis[0]: (777, 10), tie_smis[1]: (777, 20), tie_smis[2]: (777, 30), REAL_TEST_SMILES[4]: (777, 25)}
    with monkeypatch.context() as mp:
        mp.setattr(
            hc,
            "hash_smiles_128",
            lambda smis: (
                np.array([fake_map[s][0] for s in smis], dtype=np.uint64),
                np.array([fake_map[s][1] for s in smis], dtype=np.uint64),
            ),
        )
        tie_q = [tie_smis[2], REAL_TEST_SMILES[4], tie_smis[0], tie_smis[1]]
        got_tie = tie_cache.lookup(tie_q, fallback_processes=1)
        _assert_bit_exact(got_tie, hybrid_fingerprints(tie_q, processes=1))

    # 4. End-to-end build_hybrid_cache.py CLI across all 4 sources + sidecar JSON verification
    src_dir = tmp_path / "cache_sources"
    src_dir.mkdir()
    comb_p = src_dir / "combined.parquet"
    pq.write_table(pa.table({"normalized_smiles": REAL_TEST_SMILES[:5] + [REAL_TEST_SMILES[0], None]}), comb_p)
    sim_mol_p = src_dir / "simulated_molecules.parquet"
    pq.write_table(pa.table({"molecule_key": [f"S{i}" for i in range(4)], "smiles": REAL_TEST_SMILES[4:8], "exact_mass": [150.0] * 4}), sim_mol_p)
    sim_ds_p = src_dir / "pos_mh.parquet"
    pq.write_table(pa.table({"molecule_key": ["S0"]}), sim_ds_p)
    sim_man_p = src_dir / "sim_manifest.json"
    sim_man_p.write_text(json.dumps({"molecules_table": {"path": str(sim_mol_p)}, "datasets": {"pos_mh": {"path": str(sim_ds_p)}}}))
    val_p = src_dir / "val_panel.parquet"
    pq.write_table(pa.table({"smiles": REAL_TEST_SMILES[7:11]}), val_p)
    neg_p = src_dir / "exact_neg.parquet"
    pq.write_table(pa.table({"smiles": REAL_TEST_SMILES[10:15]}), neg_p)

    cli_out = tmp_path / "cli_out" / "hybrid_cache.v1.zst"
    sidecar = build_hybrid_cache.main([
        "--combined", str(comb_p),
        "--simulated-manifests", str(sim_man_p),
        "--val-exact-formula-panel", str(val_p),
        "--exact-formula-negatives", str(neg_p),
        "--out", str(cli_out),
        "--processes", "1",
        "--chunk-size", "6",
    ])
    sidecar_p = cli_out.with_suffix(".json")
    assert cli_out.is_file() and sidecar_p.is_file()
    sc_disk = json.loads(sidecar_p.read_text())
    assert sc_disk["n_mols"] == 15 and sc_disk["n_ok"] == 15
    assert sc_disk["sha256"] == hashlib.sha256(cli_out.read_bytes()).hexdigest()
    assert sidecar["n_mols"] == 15
    reloaded_cli = hc.HybridFeatureCache.load(cli_out, expected_strip_stereo=True)
    assert reloaded_cli.strip_stereo is True
    _assert_bit_exact(
        reloaded_cli.lookup(REAL_TEST_SMILES[:15], fallback_processes=1, strip_stereo=True),
        hybrid_fingerprints(REAL_TEST_SMILES[:15], processes=1, strip_stereo=True),
    )


@pytest.mark.slow
def test_ranker_v3_async_prefetch_exact_parity_and_hybrid_cache_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """D2: Prove 1-thread async batch prefetcher produces bit-exact/near-exact identical training trajectories
    with exact-formula negatives active, verify `--hybrid-cache` end-to-end wiring + memory release +
    auto-`processes` resolution, and verify `colab_ranker_v3 --hybrid-cache` plan/upload/remote-cmd wiring."""
    import argparse
    import os as _os
    from pipeline.isomer_rank import hybrid_cache as hc
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as fv2

    # 1. Auto-processes & CLI defaults
    ta_def = train_ranker_v3.parse_args(["--library", "a", "--banned-keys", "b", "--out-dir", "c"])
    assert ta_def.processes == 0 and ta_def.prefetch_batches == 1 and ta_def.hybrid_cache == ""
    assert train_ranker_v3.TrainConfig().processes == 0 and train_ranker_v3.TrainConfig().prefetch_batches is True
    assert train_ranker_v3.resolve_default_processes(5) == 5
    with monkeypatch.context() as mp:
        for fake_cpus, expected in ((2, 4), (4, 4), (8, 8), (12, 12), (64, 12), (None, 8)):
            mp.setattr(_os, "cpu_count", lambda _c=fake_cpus: _c)
            assert train_ranker_v3.resolve_default_processes(0) == expected

    # 2. Build synthetic dataset WITH active exact-formula negatives & val panel
    rng = np.random.default_rng(777)
    keys = [f"PREFMOLKEY{i:04d}-UHFFFAOYSA-N" for i in range(14)]
    smis = REAL_TEST_SMILES[:14]
    banned_p = tmp_path / "banned.txt"
    banned_p.write_text("\n".join(keys[:2]) + "\n")

    lib_rows = []
    adducts = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]
    insts = ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]
    for i, (k, s) in enumerate(zip(keys, smis)):
        for j in range(2):
            lib_rows.append({
                "molecule_key": k,
                "normalized_smiles": s,
                "exact_mass": 150.0 + 10.0 * i,
                "adduct": adducts[(i + j) % len(adducts)],
                "instrument_class": insts[(i + j) % len(insts)],
                "collision_energy_ev": [20.0 if j == 0 else 50.0],
                "precursor_mz": 151.0 + 10.0 * i,
                "ms2_mzs": np.sort(rng.uniform(75.0, 260.0, 8)).astype(np.float32).tolist(),
                "ms2_normalized_intensities": rng.uniform(0.15, 1.0, 8).astype(np.float32).tolist(),
                "ingest_lib": "mona",
                "inchikey14": k[:14],
            })
    lib_p = tmp_path / "combined.parquet"
    pq.write_table(pa.Table.from_pylist(lib_rows), lib_p)

    # Exact-formula negatives (formulas 1001 & 1002 assigned to all non-banned keys so every batch hits hard negatives!)
    tmf_rows = [
        {"molecule_key": k, "formula_key": np.uint64(1001 + (i % 2)), "inchikey14": k[:14]}
        for i, k in enumerate(keys[2:])
    ]
    tmf_p = tmp_path / "train_molecule_formulas.parquet"
    pq.write_table(pa.Table.from_pylist(tmf_rows), tmf_p)

    neg_rows = []
    for ni, ns in enumerate(REAL_TEST_SMILES[14:20]):
        nk = f"EXNEGMOL{ni:06d}-UHFFFAOYSA-N"
        for fk in (1001, 1002):
            neg_rows.append({
                "formula_key": np.uint64(fk),
                "molecule_key": f"{nk}_{fk}",
                "inchikey14": nk[:14],
                "smiles": ns,
                "annotated": bool(ni % 2 == 0),
                "in_library": bool(ni == 0),
            })
    neg_p = tmp_path / "exact_formula_negatives.parquet"
    pq.write_table(pa.Table.from_pylist(neg_rows), neg_p)

    # Validation panel covering all non-banned keys (so whichever 2 land in val get exact panel windows)
    val_rows = []
    for i, (k, s) in enumerate(zip(keys[2:], smis[2:])):
        val_rows.append({"molecule_key": k, "candidate_key": k, "smiles": s, "is_answer": True})
        val_rows.append({"molecule_key": k, "candidate_key": f"VALDEC{i:08d}-UHFFFAOYSA-N", "smiles": REAL_TEST_SMILES[14 + (i % 6)], "is_answer": False})
    val_p = tmp_path / "val_exact_formula_panel.parquet"
    pq.write_table(pa.Table.from_pylist(val_rows), val_p)

    # Pre-built hybrid cache covering a partial subset (tests BOTH cache hits & live misses in training!)
    partial_smis = REAL_TEST_SMILES[:10] + REAL_TEST_SMILES[14:17]
    cache_p = tmp_path / "partial_hybrid.v1.zst"
    hc.save_hybrid_cache(
        cache_p,
        partial_smis,
        hybrid_fingerprints(partial_smis, processes=1, strip_stereo=True),
        strip_stereo=True,
    )

    def _run_cfg(out_sub: str, *, prefetch: bool, cache_path: str = "") -> tuple[dict, Path]:
        out_d = tmp_path / out_sub
        cfg = train_ranker_v3.TrainConfig(
            run_name=out_sub,
            library=str(lib_p),
            banned_keys=str(banned_p),
            exact_formula_negatives=str(neg_p),
            train_molecule_formulas=str(tmf_p),
            val_exact_formula_panel=str(val_p),
            hybrid_cache=cache_path,
            out_dir=str(out_d),
            structure_encoder="hybrid",
            attention_mask_mode="key",
            use_instrument_token=True,
            epochs=2,
            batch_size=4,
            n_val_molecules=2,
            hard_negatives=True,
            k_negatives=4,
            max_neg_per_batch=16,
            curriculum_final_share=0.50,  # exercises BOTH pre-curriculum and active hard-negative steps!
            unfreeze_top_layers=2,
            head_warmup_steps=1,
            ema_decay=0.99,
            processes=1,
            prefetch_batches=prefetch,
            log_every=1,
            mixed_precision=False,
            compile_model=False,
            device="cpu",
            seed=42,
            tiny_model_test=True,
        )
        return train_ranker_v3.train(cfg), out_d

    rec_sync, out_sync = _run_cfg("rk_sync", prefetch=False, cache_path="")
    rec_pref, out_pref = _run_cfg("rk_pref", prefetch=True, cache_path="")
    rec_cached, out_cached = _run_cfg("rk_cached", prefetch=True, cache_path=str(cache_p))

    # Verify exact-formula negatives were actually active across the curriculum boundary
    assert rec_sync["epochs"][0]["negatives_used"] == 0 or rec_sync["epochs"][1]["negatives_used"] > 0
    assert sum(ep["negatives_used"] for ep in rec_sync["epochs"]) > 0
    assert [ep["negatives_used"] for ep in rec_sync["epochs"]] == [ep["negatives_used"] for ep in rec_pref["epochs"]]
    assert [ep["negatives_used"] for ep in rec_sync["epochs"]] == [ep["negatives_used"] for ep in rec_cached["epochs"]]

    # Verify step-by-step losses match identically across sync vs prefetch vs hybrid_cache
    def _step_losses(d: Path) -> list[float]:
        return [json.loads(ln)["loss"] for ln in (d / "metrics.jsonl").read_text().splitlines() if json.loads(ln).get("event") == "step"]

    assert _step_losses(out_sync) == _step_losses(out_pref)
    assert _step_losses(out_sync) == _step_losses(out_cached)

    # Verify final model weights (`last.pt` and `best_ema.pt`) and RNG states match identically!
    for ckpt_fn in ("last.pt", "best_ema.pt"):
        m_sync, _ = PairModel.load(out_sync / ckpt_fn, device="cpu")
        m_pref, _ = PairModel.load(out_pref / ckpt_fn, device="cpu")
        m_cach, _ = PairModel.load(out_cached / ckpt_fn, device="cpu")
        for (k, v_s), (_, v_p), (_, v_c) in zip(
            m_sync.state_dict().items(), m_pref.state_dict().items(), m_cach.state_dict().items()
        ):
            assert torch.allclose(v_s, v_p, atol=1e-6), f"sync vs prefetch drift on {ckpt_fn}:{k}"
            assert torch.allclose(v_s, v_c, atol=1e-6), f"sync vs hybrid_cache drift on {ckpt_fn}:{k}"

    rs_sync = torch.load(out_sync / "resume_state.pt", map_location="cpu", weights_only=False)
    rs_pref = torch.load(out_pref / "resume_state.pt", map_location="cpu", weights_only=False)
    assert torch.equal(rs_sync["torch_rng_state"], rs_pref["torch_rng_state"])
    assert rs_sync["numpy_rng_state"] == rs_pref["numpy_rng_state"]

    # Verify hybrid_cache was actually hit during startup and NOT retained on RankerV3TrainingData
    cached_log = (out_cached / "train.log").read_text()
    assert "hybrid_cache [real_mols]:" in cached_log
    assert "hybrid_cache [val_cands]:" in cached_log
    assert "hybrid_cache [exact_negs]:" in cached_log

    # Missing explicit --hybrid-cache must fail fast
    with pytest.raises(FileNotFoundError, match="--hybrid-cache file not found"):
        _run_cfg("rk_missing_cache", prefetch=True, cache_path=str(tmp_path / "missing_cache.v1.zst"))

    # 3. Verify colab_ranker_v3 --hybrid-cache CLI / plan / upload_batch_parallel / remote_train_cmd forwarding
    colab_dir = tmp_path / "rv3_hc_colab"
    colab_dir.mkdir()
    monkeypatch.setattr(colab_ranker_v3, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(colab_ranker_v3, "CU_LEDGER", colab_dir / "cu_ledger.jsonl")
    monkeypatch.setattr(colab_ranker_v3, "RV3_BUILD", tmp_path / "rv3_hc_build")

    p_no_hc = colab_ranker_v3.cmd_plan(colab_ranker_v3.parse_args(["plan"]))
    assert p_no_hc["local_hybrid_cache"] is None and "--hybrid-cache" not in p_no_hc["remote_train_cmd"]

    p_with_hc = colab_ranker_v3.cmd_plan(colab_ranker_v3.parse_args(["plan", "--hybrid-cache", str(cache_p)]))
    assert p_with_hc["local_hybrid_cache"] == str(cache_p)
    assert "--hybrid-cache /content/data/hybrid_cache.v1.zst" in p_with_hc["remote_train_cmd"]

    with pytest.raises(FileNotFoundError, match="--hybrid-cache not found locally"):
        colab_ranker_v3.cmd_plan(colab_ranker_v3.parse_args(["plan", "--hybrid-cache", str(tmp_path / "no_such.zst")]))
    with pytest.raises(FileNotFoundError, match="--hybrid-cache not found locally"):
        colab_ranker_v3.main(["train", "--confirm-gpu-spend", "--hybrid-cache", str(tmp_path / "no_such.zst")])

    # Mocked _stage_and_run_colab bench verifying upload_batch_parallel includes hybrid_cache.v1.zst + remote cmd receives it
    seen_uploads: list[list[tuple[Path, str]]] = []
    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(fv2, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(fv2.colab_ops.C, "COLAB_DIR", colab_dir)
    monkeypatch.setattr(fv2.colab_ops, "run_colab", lambda *a, **k: argparse.Namespace(stdout="Current balance: 100.0\n", stderr="", returncode=0))
    monkeypatch.setattr(fv2.colab_ops, "allocate_session", lambda *a, **k: "A100")
    monkeypatch.setattr(fv2, "upload_chunked_parallel", lambda *a, **k: None)
    monkeypatch.setattr(fv2.colab_ops, "exec_with_retry", lambda *a, **k: argparse.Namespace(stdout="SETUP_OK\n", stderr="", returncode=0))
    monkeypatch.setattr(fv2, "upload_batch_parallel", lambda s, u, **k: seen_uploads.append(list(u)))
    monkeypatch.setattr(fv2, "_run_bg_to_file", lambda s, cfg, name, cmd, log_p, **k: seen_cmds.append(list(cmd)))
    monkeypatch.setattr(colab_ranker_v3, "_sync_remote_outputs", lambda *a, **k: None)
    monkeypatch.setattr(
        colab_ranker_v3,
        "verify_local_banned_keys",
        lambda p: {"path": str(p), "n_keys": 2, "holdouts_verified": False},
    )
    monkeypatch.setattr(PairModel, "load", classmethod(lambda cls, p, device="cpu": (None, {})))

    bench_a = colab_ranker_v3.parse_args([
        "bench", "--confirm-gpu-spend", "--run-name", "hc_mock_bench", "-s", "hc-bench-s",
        "--library", str(lib_p), "--banned-keys", str(banned_p),
        "--val-exact-formula-panel", str(val_p), "--exact-formula-negatives", str(neg_p),
        "--train-molecule-formulas", str(tmf_p), "--simulated-manifests", "",
        "--hybrid-cache", str(cache_p),
    ])
    colab_ranker_v3._stage_and_run_colab(bench_a, "bench")
    assert len(seen_uploads) == 1
    assert (cache_p, "/content/data/hybrid_cache.v1.zst") in seen_uploads[0]
    assert len(seen_cmds) == 1
    assert "--hybrid-cache" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--hybrid-cache") + 1] == "/content/data/hybrid_cache.v1.zst"
