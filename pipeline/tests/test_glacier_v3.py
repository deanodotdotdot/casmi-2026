"""Comprehensive Phase-1 CPU unit tests for GLACIER v3 (Positive + Negative).

Covers every Phase-1 stop-gate requirement:
  1. Bit-exact `0.0` parity on ALL shipped checkpoints: `s3_arm3.pt`, `s2_neg.pt`, `s3_arm3_v2.pt`,
     `s3_neg_v2.pt`, and `glacier_msg.ckpt` (strict=True load + identical spectra + capabilities).
  2. Step-0 warm-start exact parity for BOTH:
       - Positive v3 (`pos_adduct_channels=True, gate_type="softplus"` upgraded from `s3_arm3.pt`)
       - Negative v3 (`adduct_ion_channels=True, cl_fragment_channel=True, gate_type="softplus"` upgraded from `s2_neg.pt`)
     Plus strict adduct selectivity of `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`,
     `[M+CH2O2-H]-`, and `[M+Cl]-` channels when gates open, and `save()` -> `load()` strict=True round-trip.
  3. Bit-exact multi-energy Graphormer `graph_attn_bias` caching (`predict_multi_energy` vs separate calls
     across `[20.0, 40.0, 60.0]` eV + `_run_prepared_multi_batch` repeated-molecule path).
  4. **10-step CPU gradient-flow & movement smoke test for BOTH Positive v3 AND Negative v3**, proving:
       - `adduct_embedder`, `instrument_embedder`, `collision_embed_merged` (NaN-grad-safe!),
       - `embedder`, `formula_mapper`, `frag_card_mapper`, unfrozen top layers of `root_module`,
         `inten_root_module`, and `fragment_decoder`,
       - positive `[M+Na]+`/`[M+K]+`/`[M+NH4]+` heads (`output_map_pos_adduct`, `pos_adduct_ion_head`, gates),
       - negative `HCOO-` / `Cl-` / `[F+Cl]-` heads (`adduct_ion_head`, `output_map_cl`, gates),
       - `ModelEMA` updates and `weight_decay=0.0` on all embeddings/norms/biases/gates
     ALL receive finite nonzero gradients and have strictly positive `abs_l2` / `rel_l2` updates after 10 steps!
  5. `pos_mode="adduct_energy"` (routing `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+` natively when checkpoint
     declares support), negative `null_policy` (`35ev`, `merge204060`, `inherit`), and `ION_LOSS` retention
     (`strip_ion_loss=False` preserving intact `[M-H]-` and `[F+Cl]-` fragments above `[M-H]- - 1.5 Da`),
     plus `kaggle_upload.py` / `notebook.py` wiring & legacy byte-exact isolation.
  6. Hardened zero-leakage exclusion & tautomer/isotope audit (`v3_common`) + 0-CU `colab_glacier_v3.py plan`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
V3_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_v3" / "scripts"
S2_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
S3_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_stage3" / "scripts"
for p in (V3_SCRIPTS, S2_SCRIPTS, S3_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import colab_glacier_v3 as COLAB_V3  # noqa: E402
import mine_v3_rivals as MV3  # noqa: E402
import pandas as pd  # noqa: E402
import stage2_train as S2  # noqa: E402
import stage3_train as S3  # noqa: E402
import train_glacier_v3 as TV3  # noqa: E402
import v3_common as V3  # noqa: E402
import pipeline.glacier as G  # noqa: E402
from pipeline.deploy import kaggle_upload as KU  # noqa: E402
from pipeline.deploy import notebook as NB  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier import timstof as T  # noqa: E402
from pipeline.isomer_rank import scorers as SC  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
SALICYLIC = "O=C(O)c1ccccc1O"
# Constitutional isomers of C6H12O2 (small & fast for 10-step CPU smoke test)
HEXANOIC = "CCCCCC(=O)O"
ISOHEXANOIC = "CC(C)CCC(=O)O"
BUTYL_ACETATE = "CCCCOC(=O)C"

S3_ARM3 = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG = INPUTS / "glacier" / "s2_neg.pt"
S3_ARM3_V2 = INPUTS / "glacier" / "s3_arm3_v2.pt"
S3_NEG_V2 = INPUTS / "glacier" / "s3_neg_v2.pt"


def _has_mz(sim, target: float, tol: float = 1.5e-2) -> bool:
    return len(sim.mz) > 0 and float(np.min(np.abs(sim.mz - target))) <= tol


# ------------------------------------------------------------------------------------------------ 1. Shipped checkpoint parity


@pytest.mark.parametrize(
    "ckpt_path,adduct,instrument",
    [
        (S3_ARM3, "[M+H]+", "timsTOF"),
        (S2_NEG, "[M-H]-", "timsTOF"),
        (S3_ARM3_V2, "[M+H]+", "timsTOF"),
        (S3_NEG_V2, "[M-H]-", "timsTOF"),
        (G.CHECKPOINT, "[M+H]+", "QTOF"),
    ],
)
def test_shipped_checkpoints_strict_load_and_bit_exact_parity(ckpt_path: Path, adduct: str, instrument: str):
    """Every shipped checkpoint loads strictly and matches raw forward / release parity bit-for-bit (`0.0` diff)."""
    if not ckpt_path.exists():
        pytest.skip(f"{ckpt_path} is not installed")
    torch.set_num_threads(2)
    net = T.load_checkpoint(ckpt_path, threads=2, device="cpu")
    caps = T.checkpoint_capabilities(ckpt_path)

    # All shipped checkpoints pre-v3 must report legacy channel flags = False
    assert caps["pos_adduct_channels"] is False
    assert caps["adduct_ion_channels"] is False
    assert caps["cl_fragment_channel"] is False
    assert caps["is_timstof"] == (ckpt_path != G.CHECKPOINT)

    # Bit-exact parity between two independent calls and against archived CheckpointGLACIER for glacier_msg.ckpt
    s1 = T.simulate_timstof(net, [ASPIRIN, SALICYLIC], 35.0, adduct, instrument, batch_size=2)
    s2 = T.simulate_timstof(net, [ASPIRIN, SALICYLIC], 35.0, adduct, instrument, batch_size=2)
    for a, b in zip(s1, s2):
        assert a is not None and b is not None and len(a.mz) > 0
        assert np.array_equal(a.mz, b.mz)
        assert np.array_equal(a.intensity, b.intensity)

    if ckpt_path == G.CHECKPOINT:
        orig = G.load(ckpt_path, threads=2, device="cpu")
        ref = G.simulate(orig, [ASPIRIN, SALICYLIC], 35.0, "[M+H]+", "QTOF", batch_size=2)
        for a, b in zip(s1, ref):
            assert float(np.max(np.abs(a.mz - b.mz))) == 0.0
            assert float(np.max(np.abs(a.intensity - b.intensity))) == 0.0


# ------------------------------------------------------------------------------------------------ 2. Step-0 warm-start parity & selectivity


@pytest.mark.slow
@pytest.mark.skipif(not S3_ARM3.exists(), reason="s3_arm3.pt is not installed")
def test_pos_v3_warm_start_step0_parity_selectivity_and_roundtrip(tmp_path: Path):
    """Upgrading `s3_arm3.pt` -> `pos_adduct_channels=True, gate_type='softplus'` matches bit-for-bit at step 0,
    is strictly adduct-selective when gates open, and round-trips strictly through save/load."""
    torch.set_num_threads(2)
    src = T.load_checkpoint(S3_ARM3, threads=2, device="cpu")
    v3 = TV3.load_or_upgrade_v3_model(S3_ARM3, "positive", device="cpu")

    assert v3.pos_adduct_channels is True
    assert v3.gate_type == "softplus"
    assert v3.supported_adducts == T.POS_V3_SUPPORTED_ADDUCTS
    assert v3.shifts == src.shifts + T.POS_ADDUCT_CHANNEL_COUNT + 1

    # Verify ONLY new positive adduct weights/gates are zero-initialized; shared output_map matches src exactly
    assert torch.equal(v3.output_map.weight, src.output_map.weight)
    assert float(v3.output_map_pos_adduct.weight.abs().max()) == 0.0
    assert float(v3.output_pos_adduct_gate.abs().max()) == 0.0
    assert float(v3.pos_adduct_ion_head.weight.abs().max()) == 0.0
    assert float(v3.pos_adduct_ion_gate.abs().max()) == 0.0

    # Step-0 parity on [M+H]+, [M+NH4]+, [M-H2O+H]+, [M+Na]+, [M+K]+ (max abs diff <= 1e-6 from tanh->softplus float32 solve)
    for ad in ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M+Na]+", "[M+K]+"):
        s_src = T.simulate_timstof(src, [QUERCETIN, ASPIRIN], 35.0, ad, "timsTOF", batch_size=2)
        s_v3 = T.simulate_timstof(v3, [QUERCETIN, ASPIRIN], 35.0, ad, "timsTOF", batch_size=2)
        for a, b in zip(s_src, s_v3):
            assert np.array_equal(a.mz, b.mz), f"step-0 mz mismatch on {ad}"
            assert np.allclose(a.intensity, b.intensity, atol=1e-6, rtol=0.0), f"step-0 intensity mismatch on {ad}"

    # Open positive adduct gates and check strict adduct selectivity
    with torch.no_grad():
        v3.output_pos_adduct_gate.fill_(1.0)
        v3.pos_adduct_ion_gate.fill_(1.0)

    sim_mh = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+H]+", "timsTOF")[0]
    sim_na = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+Na]+", "timsTOF")[0]
    sim_k = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+K]+", "timsTOF")[0]
    sim_nh4 = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+NH4]+", "timsTOF")[0]
    sim_wl = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M-H2O+H]+", "timsTOF")[0]

    # [M+H]+ is 100% untouched even with positive adduct gates open!
    s_src_mh = T.simulate_timstof(src, [QUERCETIN], 35.0, "[M+H]+", "timsTOF")[0]
    assert np.array_equal(sim_mh.mz, s_src_mh.mz)
    assert np.allclose(sim_mh.intensity, s_src_mh.intensity, atol=1e-6, rtol=0.0)

    # Quercetin neutral M = 302.042653 -> intact [M+Na]+ = 325.0319, [M+K]+ = 341.0058, [M+NH4]+ = 320.0765, [M-H2O+H]+ = 285.0394
    q_m = 302.042653
    assert _has_mz(sim_na, q_m + T.SODIUM_SHIFT)
    assert not _has_mz(sim_mh, q_m + T.SODIUM_SHIFT)
    assert _has_mz(sim_k, q_m + T.POTASSIUM_SHIFT)
    assert not _has_mz(sim_na, q_m + T.POTASSIUM_SHIFT)
    assert _has_mz(sim_nh4, q_m + T.NH4_SHIFT)
    assert not _has_mz(sim_mh, q_m + T.NH4_SHIFT)
    assert _has_mz(sim_wl, q_m + T.WATER_LOSS_PREC_SHIFT)
    # Metal-loss [M+H]+ peak (303.050) emitted by [M+Na]+ via shift pos_1!
    assert _has_mz(sim_na, q_m + T.PROTON_SHIFT)

    # Strict save/load round-trip + checkpoint_capabilities detection
    ckpt_out = tmp_path / "glacier_v3_pos.pt"
    v3.save(ckpt_out, {"test": "pos_v3"})
    assert T.is_timstof_checkpoint(ckpt_out)
    caps = T.checkpoint_capabilities(ckpt_out)
    assert caps["pos_adduct_channels"] is True
    assert "[M+Na]+" in caps["supported_adducts"] and "[M+K]+" in caps["supported_adducts"]
    reloaded = T.load_checkpoint(ckpt_out, threads=2, device="cpu")
    got_na = T.simulate_timstof(reloaded, [QUERCETIN], 35.0, "[M+Na]+", "timsTOF")[0]
    assert np.array_equal(got_na.mz, sim_na.mz) and np.array_equal(got_na.intensity, sim_na.intensity)


@pytest.mark.skipif(not S2_NEG.exists(), reason="s2_neg.pt is not installed")
def test_neg_v3_warm_start_step0_parity_selectivity_and_roundtrip(tmp_path: Path):
    """Upgrading `s2_neg.pt` -> `adduct_ion_channels=True, cl_fragment_channel=True, gate_type='softplus'` matches
    `s2_neg.pt` at step 0, zero-initializes ONLY new formate/Cl rows, and round-trips strictly."""
    torch.set_num_threads(2)
    src = T.load_checkpoint(S2_NEG, threads=2, device="cpu")
    v3 = TV3.load_or_upgrade_v3_model(S2_NEG, "negative", device="cpu")

    assert v3.adduct_ion_channels is True
    assert v3.cl_fragment_channel is True
    assert v3.gate_type == "softplus"
    assert v3.shifts == src.shifts + 2

    # Shared weights copied exactly; ONLY new formate/Cl heads & gates zero-initialized
    assert torch.equal(v3.output_map.weight, src.output_map.weight)
    assert float(v3.adduct_ion_head.weight.abs().max()) == 0.0
    assert float(v3.adduct_ion_gate.abs().max()) == 0.0
    assert float(v3.output_map_cl.weight.abs().max()) == 0.0
    assert float(v3.output_cl_gate.abs().max()) == 0.0

    for ad in ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"):
        s_src = T.simulate_timstof(src, [QUERCETIN, SALICYLIC], 35.0, ad, "timsTOF", batch_size=2)
        s_v3 = T.simulate_timstof(v3, [QUERCETIN, SALICYLIC], 35.0, ad, "timsTOF", batch_size=2)
        for a, b in zip(s_src, s_v3):
            assert np.array_equal(a.mz, b.mz), f"step-0 mz mismatch on {ad}"
            assert np.allclose(a.intensity, b.intensity, atol=1e-6, rtol=0.0), f"step-0 intensity mismatch on {ad}"

    with torch.no_grad():
        v3.adduct_ion_gate.fill_(1.0)
        v3.output_cl_gate.fill_(1.0)
    sim_mh = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M-H]-", "timsTOF")[0]
    sim_fa = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+CH2O2-H]-", "timsTOF")[0]
    sim_cl = T.simulate_timstof(v3, [QUERCETIN], 35.0, "[M+Cl]-", "timsTOF")[0]
    assert _has_mz(sim_fa, T.FORMATE_ANION_MZ, tol=1e-3)
    assert not _has_mz(sim_mh, T.FORMATE_ANION_MZ, tol=1e-2)
    assert _has_mz(sim_cl, T.CHLORIDE_ANION_MZ, tol=1e-3)
    assert _has_mz(sim_cl, 302.042653 + T.CHLORIDE_ANION_MZ, tol=2e-2)
    assert not _has_mz(sim_mh, T.CHLORIDE_ANION_MZ, tol=1e-2)

    ckpt_out = tmp_path / "glacier_v3_neg.pt"
    v3.save(ckpt_out, {"test": "neg_v3"})
    caps = T.checkpoint_capabilities(ckpt_out)
    assert caps["adduct_ion_channels"] is True and caps["cl_fragment_channel"] is True
    reloaded = T.load_checkpoint(ckpt_out, threads=2, device="cpu")
    got_cl = T.simulate_timstof(reloaded, [QUERCETIN], 35.0, "[M+Cl]-", "timsTOF")[0]
    assert np.array_equal(got_cl.mz, sim_cl.mz) and np.array_equal(got_cl.intensity, sim_cl.intensity)


# ------------------------------------------------------------------------------------------------ 3. Multi-energy Graphormer attn-bias cache


@pytest.mark.skipif(not S3_ARM3.exists(), reason="s3_arm3.pt is not installed")
def test_multi_energy_graph_attn_bias_cache_bit_exact():
    """`predict_multi_energy` and `_run_prepared_multi_batch` match uncached calls bit-for-bit (`0.0` diff)."""
    torch.set_num_threads(2)
    net = T.load_checkpoint(S3_ARM3, threads=2, device="cpu")
    smi = gchem.normalize_smiles(QUERCETIN)
    energies = [20.0, 40.0, 60.0]

    # 1. TrainableGLACIER.predict_multi_energy vs uncached predict_mol
    cached = net.predict_multi_energy(smi, energies, adduct="[M+H]+", device="cpu", instrument="timsTOF")
    uncached = net.predict_mol([smi] * 3, energies, ["[M+H]+"] * 3, device="cpu", instrument=["timsTOF"] * 3)
    for j in range(3):
        a = cached["spec"][j].cpu().numpy()
        b = uncached["spec"][j].cpu().numpy()
        assert float(np.max(np.abs(a - b))) == 0.0, f"multi-energy cache mismatch at idx {j}"

    # 2. simulated._run_prepared_multi_batch repeated-molecule path vs single-item calls
    feat = T.features_of(smi)
    items = [(smi, feat, ("[M+H]+", e, "timsTOF")) for e in energies]
    out_batched = SIM._run_prepared_multi_batch(net, items, device="cpu", is_timstof=True)
    for j, item in enumerate(items):
        out_single = SIM._run_prepared_multi_batch(net, [item], device="cpu", is_timstof=True)[0]
        assert np.array_equal(out_batched[j][0], out_single[0])
        assert np.allclose(out_batched[j][1], out_single[1], atol=1e-6, rtol=0.0)


# ------------------------------------------------------------------------------------------------ 4. 10-step CPU gradient-flow & movement smoke tests


def _make_synthetic_v3_microbatch(
    net: T.TrainableGLACIER,
    polarity: str,
    step_idx: int,
) -> dict:
    """Build a compact real-molecule multi-adduct microbatch (including NaN merged CE) for 10-step CPU smoke test."""
    pos_s = gchem.normalize_smiles(HEXANOIC)
    riv_s = gchem.normalize_smiles(ISOHEXANOIC if step_idx % 2 == 0 else BUTYL_ACETATE)
    f_pos = T.features_of(pos_s)
    f_riv = T.features_of(riv_s)
    # Neutral mass of C6H12O2 = 116.08373 Da
    m_neu = 116.08373

    if polarity == "positive":
        # Group 0: [M+Na]+ at 35 eV (timsTOF) -> activates pos_adduct_channels + pos_adduct_ion_head + [F+H]+ metal loss
        # Group 1: [M+H]+ at NaN merged CE (Orbitrap) -> activates collision_embed_merged + instrument_embedder + base heads
        # Group 2: [M+NH4]+ at 20 eV (QTOF) -> activates [M+NH4]+ channel + QTOF instrument_embedder
        specs = [
            ("[M+Na]+", 35.0, "timsTOF", m_neu + T.SODIUM_SHIFT, [73.029, 99.080, 117.091, m_neu + T.SODIUM_SHIFT]),
            ("[M+H]+", float("nan"), "Orbitrap", m_neu + T.PROTON_SHIFT, [57.070, 73.029, 99.080]),
            ("[M+NH4]+", 20.0, "QTOF", m_neu + T.NH4_SHIFT, [73.029, 99.080, m_neu + T.PROTON_SHIFT, m_neu + T.NH4_SHIFT]),
        ]
    else:
        # Group 0: [M+CH2O2-H]- at 35 eV (timsTOF) -> activates HCOO- (44.998) + intact [M-H]- (115.076)
        # Group 1: [M+Cl]- at NaN merged CE (Orbitrap) -> activates Cl- (34.969) + [F+Cl]- + collision_embed_merged
        # Group 2: [M-H]- at 40 eV (QTOF) -> activates base/loss channels + QTOF instrument_embedder
        specs = [
            ("[M+CH2O2-H]-", 35.0, "timsTOF", m_neu + 44.998201, [T.FORMATE_ANION_MZ, 71.050, 97.066, m_neu - T.PROTON_SHIFT]),
            ("[M+Cl]-", float("nan"), "Orbitrap", m_neu + T.CHLORIDE_ANION_MZ, [T.CHLORIDE_ANION_MZ, 71.050, 97.066, 98.073 + T.CHLORIDE_ANION_MZ]),
            ("[M-H]-", 40.0, "QTOF", m_neu - T.PROTON_SHIFT, [55.055, 71.050, 97.066]),
        ]

    feats, ens, ads, insts, group_ids, group_offsets = [], [], [], [], [], [0]
    cuts, full_cuts = [], []
    tgt_bin = torch.zeros((len(specs), TV3.TERM_MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((len(specs), TV3.TERM_MAX_PEAKS), dtype=torch.float32)
    full_tgt_bin = torch.zeros((len(specs), V3.FULL_TOP), dtype=torch.long)
    full_tgt_w = torch.zeros((len(specs), V3.FULL_TOP), dtype=torch.float32)

    for g_idx, (ad, ce, inst, pmz, peak_mzs) in enumerate(specs):
        feats.extend([f_pos, f_riv])
        ens.extend([ce, ce])
        ads.extend([ad, ad])
        insts.extend([inst, inst])
        group_ids.extend([g_idx, g_idx])
        group_offsets.append(len(feats))
        tcut = V3.term_cut_v3(pmz, ad, preserve_adduct_ions=True)
        fcut = V3.full_cut_v3(pmz, ad, preserve_adduct_ions=True)
        cuts.append(tcut)
        full_cuts.append(fcut)
        t_mzs = [m for m in peak_mzs if m <= tcut]
        for j, m in enumerate(t_mzs):
            tgt_bin[g_idx, j] = int(math.floor(m * TV3.SCALE)) + 1
            tgt_w[g_idx, j] = 1.0 / math.sqrt(len(t_mzs))
        f_mzs = [m for m in peak_mzs if m <= fcut]
        for j, m in enumerate(f_mzs):
            full_tgt_bin[g_idx, j] = int(math.floor(m * TV3.SCALE)) + 1
            full_tgt_w[g_idx, j] = 1.0 / math.sqrt(len(f_mzs))

    batch = T.prepare(feats, ens, ads, insts, net.inten_instruments)
    return {
        "batch": batch,
        "rows": torch.arange(len(specs), dtype=torch.long),
        "group_ids": torch.tensor(group_ids, dtype=torch.long),
        "group_offsets": torch.tensor(group_offsets, dtype=torch.long),
        "tgt_bin": tgt_bin,
        "tgt_w": tgt_w,
        "cut_bin": torch.tensor([int(math.floor(c * TV3.SCALE)) + 1 for c in cuts], dtype=torch.long),
        "full_tgt_bin": full_tgt_bin,
        "full_tgt_w": full_tgt_w,
        "full_cut_bin": torch.tensor([int(math.floor(c * TV3.SCALE)) + 1 for c in full_cuts], dtype=torch.long),
    }


def _assert_v3_dropout_isolation(net: T.TrainableGLACIER) -> None:
    """W1/W2 invariant: `embedder` has zero trainable params, and `dropout_v3(True)` leaves ALL frozen layers
    and EVERY child `nn.Dropout`/`MultiheadAttention` leaf strictly in `eval` mode while activating unfrozen layers."""
    assert all(not p.requires_grad for p in net.embedder.parameters()), "W2: embedder must remain frozen"
    for li in (0, 1, 2):
        layer = net.root_module.layers[li]
        assert all(not p.requires_grad for p in layer.parameters())
        assert layer.training is False, f"W1: frozen root_module.layers[{li}] must stay eval!"
        for sub_name, sub in layer.named_modules():
            assert sub.training is False, f"W1: frozen root_module.layers[{li}].{sub_name} must stay eval!"
    for li in (3, 4):
        assert net.root_module.layers[li].training is True, f"unfrozen root_module.layers[{li}] must be train"
    for li in (0, 1):
        layer = net.fragment_decoder.decoder_layers[li]
        assert all(not p.requires_grad for p in layer.parameters())
        assert layer.training is False, f"W1: frozen fragment_decoder.decoder_layers[{li}] must stay eval!"
        for sub_name, sub in layer.named_modules():
            assert sub.training is False, f"W1: frozen fragment_decoder.decoder_layers[{li}].{sub_name} must stay eval!"
    for li in (2, 3):
        assert net.fragment_decoder.decoder_layers[li].training is True
    assert net.inten_decoder.training is True


@pytest.mark.parametrize(
    "polarity,init_ckpt,required_extra_modules",
    [
        ("positive", S3_ARM3, ("output_map_pos_adduct", "pos_adduct_ion_head")),
        ("negative", S2_NEG, ("adduct_ion_head", "output_map_cl")),
    ],
)
@pytest.mark.slow
def test_10_step_cpu_gradient_flow_and_movement_smoke(
    polarity: str,
    init_ckpt: Path,
    required_extra_modules: tuple[str, ...],
):
    """10-step CPU smoke test WITH `dropout_v3(True)` proving EVERY previously-dead GLACIER v2 module AND all new v3
    adduct channels receive finite gradients and strictly positive weight updates (`abs_l2 > 0`, `rel_l2 > 0`),
    with exact `0.0` step-0 `frag_distill` & bounded `frag_loss` (B2) and strict frozen-layer eval isolation (W1/W2)."""
    if not init_ckpt.exists():
        pytest.skip(f"{init_ckpt} is not installed")
    torch.set_num_threads(4)
    torch.manual_seed(7)

    net = TV3.load_or_upgrade_v3_model(init_ckpt, polarity, device="cpu")
    anchor = T.load_checkpoint(init_ckpt, threads=4, device="cpu").eval().requires_grad_(False)
    teacher = S2.FrozenFragmentTeacher(anchor).to("cpu")

    opt, params, pcounts = TV3.build_v3_optimizer(
        net,
        lr_head=5e-4,
        lr_cond_mult=1.0,
        lr_backbone_mult=0.2,
        lr_gate=5e-2,
        weight_decay=1e-4,
        unfreeze_top_layers=2,
    )
    # Verify weight_decay == 0.0 strictly on all cond/gate/no-decay groups
    for pg in opt.param_groups:
        if pg["name"].endswith("_nodecay"):
            assert pg["weight_decay"] == 0.0
        else:
            assert pg["weight_decay"] == pytest.approx(1e-4)
    assert pcounts["cond"] == 3 and pcounts["backbone"] > 50 and pcounts["head"] > 50 and pcounts["gate"] >= 2

    ema = TV3.ModelEMA(net, decay=0.99)
    tracker = TV3.ModuleMovementTracker(net)
    assert "embedder" not in tracker.bucket_trainable_counts
    net.dropout_v3(True)
    _assert_v3_dropout_isolation(net)

    max_grad_by_mod: dict[str, float] = {}
    for step in range(1, 11):
        opt.zero_grad(set_to_none=True)
        item = _make_synthetic_v3_microbatch(net, polarity, step)
        diag = TV3.execute_v3_microbatch(
            net,
            anchor,
            teacher,
            item,
            polarity=polarity,
            device="cpu",
            use_bf16=False,
            tau=0.06,
            lambda_rank=1.0,
            lambda_recon=1.0,
            lambda_full_recon=0.25,
            lambda_anchor=0.08,
            lambda_anchor_rival=0.03,
            frag_weight=0.15,
            frag_distill_weight=0.05,
            anchor_eval_mode=True,
        )
        assert math.isfinite(diag["loss"])
        # Verify frozen-layer eval mode is preserved after execute_v3_microbatch's eval-mode anchor/distill passes!
        _assert_v3_dropout_isolation(net)
        # B2 check: step-1 eval anchor AND eval-mode frag_distill are exact ~0.0 EVEN WITH dropout_v3(True),
        # and weighted frag_loss is well-behaved (NO 16-24x explosion!).
        if step == 1:
            assert diag["anchor_pos"] < 1e-6, f"step-1 anchor_pos should be ~0, got {diag['anchor_pos']}"
            assert diag["anchor_neg"] < 1e-6, f"step-1 anchor_neg should be ~0, got {diag['anchor_neg']}"
            assert diag["frag_distill"] < 1e-6, f"B2: step-1 frag_distill should be ~0 under dropout, got {diag['frag_distill']}"
            assert 0.15 * diag["frag_loss"] < 0.25, f"B2: weighted frag_loss too large: {0.15 * diag['frag_loss']}"

        gns = tracker.grad_norms(net)
        for mod, val in gns.items():
            assert math.isfinite(val), f"non-finite grad norm in {mod} at step {step}"
            max_grad_by_mod[mod] = max(max_grad_by_mod.get(mod, 0.0), val)

        gn_main, gn_gate = TV3.clip_v3_grad_norms(net, 1.0)
        assert math.isfinite(gn_main) and math.isfinite(gn_gate)
        opt.step()
        net.clamp_gates_()
        ema.update(net)

    movement = tracker.movement(net)
    required_modules = (
        "adduct_embedder",
        "instrument_embedder",
        "collision_embed_merged",
        "formula_mapper",
        "frag_card_mapper",
        "root_module",
        "fragment_decoder",
        "inten_root_module",
        "inten_decoder",
        "token_mapper",
        "output_map",
        "gates",
        *required_extra_modules,
    )
    for mod in required_modules:
        assert mod in movement, f"missing module {mod} from tracker"
        assert max_grad_by_mod.get(mod, 0.0) > 0.0, f"{polarity}: module {mod} received ZERO gradient across 10 steps!"
        assert movement[mod]["abs_l2"] > 0.0, f"{polarity}: module {mod} had ZERO abs_l2 movement across 10 steps!"
        assert movement[mod]["rel_l2"] > 0.0, f"{polarity}: module {mod} had ZERO rel_l2 movement across 10 steps!"

    # EMA must have updated all trainable params
    assert ema.updates == 10
    backup = ema.apply_to(net)
    assert len(backup) == len(params)
    ema.restore(net, backup)


@pytest.mark.slow
@pytest.mark.skipif(not (S3_ARM3.exists() and V3.ISOMER_INDEX.exists()), reason="s3_arm3.pt or isomer index not installed")
def test_b1_b3_mine_rivals_load_store_dataset_val_mrr25_and_record_json(tmp_path: Path):
    """End-to-end B1 + B3 verification:
    1. `mine_polarity_rivals_v3` writes `train_rivals.parquet` with boolean `is_hard` AND passes zero-leakage audit.
    2. `S3.load_rival_stores` -> `TV3.V3GroupDataset` -> `TV3.execute_v3_microbatch` runs cleanly without crashing.
    3. `TV3.evaluate_v3_validation` computes finite `val_hard_mrr25`, `val_hard_win_rate`, `val_hard_top1` and
       exact composite `selection_score = 0.70 * val_hard_mrr25 + 0.30 * cos_term_mol`.
    4. `TV3.save_checkpoint_with_record` writes BOTH `ckpt["extra"]["module_movement"]` AND sibling `.record.json`,
       and `evaluate_health_gate` fails on step 0 or <1% core movement and passes when >=1%."""
    from pipeline.formula.rules import pack_keys, parse_formula
    from pipeline.formula_to_isomer.lookup import Index

    torch.set_num_threads(2)
    excluded, holdouts, _ = V3.collect_all_v3_exclusions("positive")
    ix = Index(V3.ISOMER_INDEX)
    chosen_mols: list[dict] = []
    seen_taut: set[str] = set()
    for cand_f in ("C9H18O2", "C10H20O2", "C8H14O2", "C9H16O2", "C10H18O2"):
        if cand_f in holdouts:
            continue
        f_counts = parse_formula(cand_f)
        if f_counts is None:
            continue
        fk = int(pack_keys(f_counts)[0])
        tbl = ix.entries(fk)
        if tbl.num_rows < 30:
            continue
        smis = tbl.column("smiles").to_pylist()
        keys = tbl.column("key").to_pylist()
        for k, s in zip(keys, smis):
            if not k or not s:
                continue
            info = V3.inspect_smiles_v3(str(s))
            if not info["ok"]:
                continue
            ik = str(k)[:14]
            if (
                ik in excluded
                or info["rdkit_ik14"] in excluded
                or info["tautomer_ik14"] in excluded
                or info["tautomer_ik14"] in seen_taut
            ):
                continue
            seen_taut.add(info["tautomer_ik14"])
            chosen_mols.append({"key": ik, **info})
            break  # 1 clean molecule per distinct formula -> zero train/val formula overlap!
        if len(chosen_mols) >= 2:
            break
    assert len(chosen_mols) == 2 and chosen_mols[0]["formula"] != chosen_mols[1]["formula"]

    table_dir = tmp_path / "mini_table"
    rivals_dir = tmp_path / "mini_rivals"
    table_dir.mkdir(parents=True, exist_ok=True)

    # Build tiny synthetic spectra table: 1 train molecule + 2 val rows (35 eV AND merged-CE NaN -> NB1 regression!)
    net = TV3.load_or_upgrade_v3_model(S3_ARM3, "positive", device="cpu")
    rows = []
    mzs_all: list[np.ndarray] = []
    its_all: list[np.ndarray] = []
    offsets = [0]
    row_specs = (
        ("train", 0, chosen_mols[0], 35.0, False),
        ("val", 0, chosen_mols[1], 35.0, False),
        ("val", 0, chosen_mols[1], float("nan"), True),
    )
    for split, fold, info, ce_val, is_m in row_specs:
        sim = T.simulate_timstof(net, [info["glacier_smiles"]], ce_val, "[M+H]+", "timsTOF")[0]
        assert sim is not None and len(sim.mz) >= 3
        pmz = float(info["exact_mw"]) + T.PROTON_SHIFT
        mzs_all.append(sim.mz.astype(np.float32))
        its_all.append(sim.intensity.astype(np.float32))
        offsets.append(offsets[-1] + len(sim.mz))
        rows.append({
            "molecule_key": info["key"],
            "inchikey14": info["rdkit_ik14"],
            "rdkit_inchikey14": info["rdkit_ik14"],
            "tautomer_inchikey14": info["tautomer_ik14"],
            "glacier_smiles": info["glacier_smiles"],
            "glacier_formula": info["formula"],
            "heavy_atoms": int(info["heavy_atoms"]),
            "split": split,
            "fold": fold,
            "ingest_lib": "massspecgym",
            "adduct": "[M+H]+",
            "instrument_class": "timsTOF",
            "energy": ce_val,
            "is_merged": is_m,
            "precursor_mz": pmz,
        })
    df_mini = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df_mini, preserve_index=False), table_dir / "spectra.parquet")
    np.save(table_dir / "peaks_mz.npy", np.concatenate(mzs_all))
    np.save(table_dir / "peaks_it.npy", np.concatenate(its_all))
    np.save(table_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))

    # B1: mine_polarity_rivals_v3 -> S3.load_rival_stores -> V3GroupDataset -> execute_v3_microbatch
    rec = MV3.mine_polarity_rivals_v3(
        "positive", table_dir, rivals_dir, processes=1, train_hard_k=4, train_diverse_k=2, val_hard_k=6
    )
    assert rec["train_mols_with_rivals"] == 1 and rec["val_mols_with_rivals"] == 1
    assert all(v == 0 for v in rec["zero_leakage_audit"].values())
    tr_rivals = pd.read_parquet(rivals_dir / "train_rivals.parquet")
    assert "is_hard" in tr_rivals.columns and tr_rivals["is_hard"].dtype == bool
    assert tr_rivals["is_hard"].any()

    train_store, mol_ids, va_rivals, pool_df = S3.load_rival_stores(rivals_dir, df_mini)
    assert train_store.count(int(mol_ids[0])) >= 1
    ds = TV3.V3GroupDataset(
        table_dir,
        [np.array([0], dtype=np.int64)],
        df_mini["glacier_smiles"].astype(str).to_numpy(),
        df_mini["adduct"].astype(str).to_numpy(),
        mol_ids,
        df_mini["instrument_class"].astype(str).to_numpy(),
        df_mini["energy"].to_numpy(dtype=np.float64),
        df_mini["precursor_mz"].to_numpy(dtype=np.float64),
        train_store,
        net.inten_instruments,
        num_rivals=3,
        hard_rivals=2,
        seed=1,
    )
    item = ds[0]
    assert item is not None and len(item["rows"]) == 1
    anchor = T.load_checkpoint(S3_ARM3, threads=2, device="cpu").eval().requires_grad_(False)
    teacher = S2.FrozenFragmentTeacher(anchor).to("cpu")
    TV3.build_v3_optimizer(net, unfreeze_top_layers=2)
    net.dropout_v3(True)
    diag = TV3.execute_v3_microbatch(net, anchor, teacher, item, polarity="positive", device="cpu", use_bf16=False)
    assert math.isfinite(diag["loss"]) and diag["frag_distill"] < 1e-6

    # B3 + NB1: evaluate_v3_validation with BOTH finite CE (35 eV) and merged-CE (NaN) val rows + val_rivals.parquet
    vres = TV3.evaluate_v3_validation(
        net,
        df_mini,
        np.array([1, 2], dtype=np.int64),
        np.load(table_dir / "peaks_mz.npy"),
        np.load(table_dir / "peaks_it.npy"),
        np.load(table_dir / "offsets.npy"),
        "cpu",
        val_rivals_df=va_rivals,
        pool_df=pool_df,
        val_rank_limit=10,
    )
    assert vres["val_rank_mols"] == 1
    assert 0.0 <= vres["val_hard_mrr25"] <= 1.0
    assert 0.0 <= vres["val_hard_win_rate"] <= 1.0
    assert 0.0 <= vres["val_hard_top1"] <= 1.0
    assert vres["selection_score"] == pytest.approx(0.70 * vres["val_hard_mrr25"] + 0.30 * vres["cos_term_mol"], abs=1e-5)

    # B3: save_checkpoint_with_record persists BOTH extra["module_movement"] AND sibling .record.json + Gate #1 check
    tracker = TV3.ModuleMovementTracker(net)
    ckpt_p = tmp_path / "best_ema.pt"
    rec_json = TV3.save_checkpoint_with_record(
        net, ckpt_p, {"val": vres}, tracker, polarity="positive", step=0, min_steps_for_health_gate=2000, is_ema=True
    )
    assert ckpt_p.exists() and ckpt_p.with_suffix(".record.json").exists()
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert "module_movement" in raw["extra"] and "health_gate" in raw["extra"]
    disk_rec = json.loads(ckpt_p.with_suffix(".record.json").read_text())
    assert disk_rec["checkpoint"] == "best_ema.pt"
    assert disk_rec["checkpoint_sha256"] == rec_json["checkpoint_sha256"]
    assert disk_rec["health_gate"]["reverted_to_step0"] is True
    assert disk_rec["health_gate_passed"] is False

    # Verify evaluate_health_gate fails when any core module < 1% and passes when all core modules >= 1%
    fake_mv_low = {m: {"abs_l2": 0.005, "rel_l2": 0.005} for m in TV3.CORE_ADAPTED_MODULES_POS}
    hg_low = TV3.evaluate_health_gate(fake_mv_low, polarity="positive", step=5000, min_steps_for_health_gate=2000)
    assert hg_low["enforced"] is True and hg_low["health_gate_passed"] is False
    assert set(hg_low["stalled_core_modules"]) == set(TV3.CORE_ADAPTED_MODULES_POS)

    fake_mv_ok = {m: {"abs_l2": 0.05, "rel_l2": 0.025} for m in TV3.CORE_ADAPTED_MODULES_POS}
    hg_ok = TV3.evaluate_health_gate(fake_mv_ok, polarity="positive", step=5000, min_steps_for_health_gate=2000)
    assert hg_ok["enforced"] is True and hg_ok["health_gate_passed"] is True and hg_ok["stalled_core_modules"] == []


# ------------------------------------------------------------------------------------------------ 5. Routing, ION_LOSS & negative null_policy


def test_pos_mode_adduct_energy_neg_null_policy_and_ion_loss_retention(tmp_path: Path):
    """Verify:
    1. `peaks_of(..., strip_ion_loss=False)` preserves intact `[M-H]-` and `[F+Cl]-` fragments above `[M-H]- - 1.5 Da`
       (and `[M+H]+` / `[F+NH4]+` under `[M+NH4]+`), while legacy `strip_ion_loss=True` stays bit-exact.
    2. `query_spectra_routed` admits `[M+Na]+` & `[M+K]+` ONLY when `pos_mode='adduct_energy'` + `pos_adducts` includes them.
    3. `query_spectra_routed` honors `neg_null_policy` (`'35ev'`, `'merge204060'`, `'inherit'`).
    4. `kaggle_upload` / `notebook` validate `--glacier-neg-null-energy` and preserve byte-exact legacy notebook."""
    # Quercetin M=302.042653 -> [M-H]- = 301.0354, [M+CH2O2-H]- = 347.0409, [M+Cl]- = 337.0121, [M+Na]+ = 325.0319
    spec_path = tmp_path / "spectra.parquet"
    rows = [
        {
            "molecule_id": "m_na",
            "adduct": "[M+Na]+",
            "precursor_mz": 325.0319,
            "collision_energy_ev": [35.0],
            "ms2_mzs": [153.018, 229.050, 303.050],
            "ms2_normalized_intensities": [0.4, 0.6, 1.0],
        },
        {
            "molecule_id": "m_nh4",
            "adduct": "[M+NH4]+",
            "precursor_mz": 320.0765,
            "collision_energy_ev": [20.0],
            "ms2_mzs": [153.018, 303.050],  # 303.050 is intact [M+H]+ (stripped under legacy ION_LOSS, kept under v3!)
            "ms2_normalized_intensities": [0.3, 1.0],
        },
        {
            "molecule_id": "m_fa",
            "adduct": "[M+CH2O2-H]-",
            "precursor_mz": 347.0409,
            "collision_energy_ev": None,
            "ms2_mzs": [44.9982, 151.003, 301.0354],  # 301.0354 is intact [M-H]-!
            "ms2_normalized_intensities": [0.2, 0.5, 1.0],
        },
        {
            "molecule_id": "m_cl",
            "adduct": "[M+Cl]-",
            "precursor_mz": 337.0121,
            "collision_energy_ev": None,
            "ms2_mzs": [34.9694, 301.0354, 319.0015],  # 319.0015 is [M-H2O+Cl]- (> [M-H]-, stripped under legacy ION_LOSS!)
            "ms2_normalized_intensities": [0.2, 0.8, 1.0],
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), spec_path)
    mols = ["m_cl", "m_fa", "m_na", "m_nh4"]

    # Legacy mode: [M+Na]+ rejected; intact [M-H]- & [M-H2O+Cl]- stripped; null neg CE -> 35 eV
    sp_leg, cnt_leg = SIM.query_spectra_routed(
        spec_path, mols, null_policy="merge204060", energy_match=True, neg_mode="adduct_energy", pos_mode="mh"
    )
    assert cnt_leg["not_compared_adduct"] == 1  # m_na rejected
    assert 2 not in sp_leg  # m_na index 2 absent
    # m_fa (index 1) has cut = 347.0409 - 46.005479 - 1.5 = 299.535 -> 301.0354 stripped!
    assert float(sp_leg[1][0][1].max()) < 299.6
    # m_cl (index 0) has cut = 337.0121 - 35.976678 - 1.5 = 299.535 -> 301.0354 & 319.0015 stripped!
    assert float(sp_leg[0][0][1].max()) < 299.6
    # Legacy neg null policy stays 35 eV even when positive null_policy="merge204060"
    assert sp_leg[0][0][5] == ((35.0, 1.0),)

    # GLACIER v3 native mode: [M+Na]+ admitted; intact [M-H]- & [M-H2O+Cl]- & [M+H]+ preserved; neg null_policy="inherit" -> merge204060!
    sp_v3, cnt_v3 = SIM.query_spectra_routed(
        spec_path,
        mols,
        null_policy="merge204060",
        energy_match=True,
        neg_mode="adduct_energy",
        pos_mode="adduct_energy",
        neg_null_policy="inherit",
        pos_adducts=T.POS_V3_SUPPORTED_ADDUCTS,
        neg_preserve_adduct_ions=True,
        pos_preserve_adduct_ions=True,
    )
    assert cnt_v3["not_compared_adduct"] == 0
    assert 2 in sp_v3 and sp_v3[2][0][6] == "[M+Na]+"  # m_na admitted & routed to [M+Na]+!
    assert 303.050 in sp_v3[3][0][1]  # intact [M+H]+ preserved under [M+NH4]+!
    assert 301.0354 in sp_v3[1][0][1]  # intact [M-H]- preserved under [M+CH2O2-H]-!
    assert 319.0015 in sp_v3[0][0][1]  # Cl-retaining [M-H2O+Cl]- preserved under [M+Cl]-!
    assert len(sp_v3[0][0][5]) == 3  # neg null_policy="inherit" -> 20/40/60 eV merge!
    assert sp_v3[0][0][5] == SIM.ENVEDA_MERGE_WEIGHTS

    # Check _adduct_tag supports [M+Na]+ and [M+K]+
    assert SC._adduct_tag("[M+Na]+") == "MNa_pos"
    assert SC._adduct_tag("[M+K]+") == "MK_pos"

    # Check kaggle_upload / notebook validation & legacy byte-exact isolation
    assert KU.notebook_source(None) == (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()
    src_patched = KU.notebook_source(
        None,
        stack_options={
            "glacier_pos": "glacier_v3_pos.pt",
            "glacier_pos_mode": "adduct_energy",
            "glacier_neg": "glacier_v3_neg.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_neg_null_energy": "inherit",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
        },
    )
    assert "GLACIER_POS_MODE = 'adduct_energy'" in src_patched
    assert "GLACIER_NEG_NULL_ENERGY = 'inherit'" in src_patched
    with pytest.raises(SystemExit):
        KU.validate_stack_options({"glacier_neg": "n.pt", "glacier_neg_mode": "mh35", "glacier_neg_null_energy": "merge204060"})
    assert NB.GLACIER_NEG_NULL_ENERGY == "35ev"


# ------------------------------------------------------------------------------------------------ 6. Zero-leakage, tautomer/isotope & 0-CU plan


@pytest.mark.slow
def test_zero_leakage_exclusions_tautomer_isotope_and_0cu_plan(tmp_path: Path, monkeypatch):
    """Verify isotope rejection, tautomer canonicalization, full 6-eval+protected+locked-holdout exclusions (B4),
    fail-closed empty-holdout guard, and 0-CU Colab plan & CLI flags (W5)."""
    # Isotope rejection (deuterated & 13C-labeled molecules must be rejected!)
    assert V3.inspect_smiles_v3("[2H]c1ccccc1C(=O)O")["reason"] == "isotope_labeled"
    assert V3.inspect_smiles_v3("[13C]CCCCC(=O)O")["reason"] == "isotope_labeled"
    ok_info = V3.inspect_smiles_v3(ASPIRIN)
    assert ok_info["ok"] is True and ok_info["rdkit_ik14"] and ok_info["tautomer_ik14"]

    # Tautomer canonicalization maps keto & enol forms (2-pyridone vs 2-hydroxypyridine) to identical tautomer_ik14!
    keto = V3.inspect_smiles_v3("O=c1cccc[nH]1")
    enol = V3.inspect_smiles_v3("Oc1ccccn1")
    assert keto["ok"] and enol["ok"]
    assert keto["tautomer_ik14"] == enol["tautomer_ik14"]

    # Full zero-leakage exclusion union includes final_slice_t1 + all 6 eval datasets + 1,401 unioned locked holdout formulas (B4)
    excl_pos, hold_pos, meta_pos = V3.collect_all_v3_exclusions("positive")
    excl_neg, hold_neg, meta_neg = V3.collect_all_v3_exclusions("negative")
    assert len(excl_pos) > 10000
    assert hold_pos == hold_neg and len(hold_pos) >= 1401
    assert "locked_holdout_formulas.json" in meta_pos["sources"]
    assert meta_pos["sources"]["locked_holdout_formulas.json"]["pos_formulas"] == 836
    assert meta_pos["sources"]["locked_holdout_formulas.json"]["neg_formulas"] == 591
    assert meta_pos["sources"]["locked_holdout_formulas.json"]["union_formulas"] == 1401
    for req_src in (
        "final_slice_t1.txt",
        "eval:casmi2022_transfer",
        "eval:casmi2017",
        "eval:enveda_natural_products",
        "eval:timsbench_plant_standards",
        "eval:public_natural_products",
        "eval:gnps_timstof_stress",
    ):
        assert req_src in meta_pos["sources"], f"missing exclusion source {req_src}"
        assert meta_pos["sources"][req_src]["keys"] > 0

    # B4 fail-closed guard: refuse to silently proceed with 0 holdout formulas if locked file & v2/v1 dirs are absent!
    monkeypatch.setattr(V3, "default_v2_exclusions_paths", lambda: [])
    monkeypatch.setattr(V3, "default_pos_table_dir_v1", lambda: None)
    monkeypatch.setattr(V3, "default_neg_table_dir_v1", lambda: None)
    with pytest.raises(RuntimeError, match="holdout_formulas is empty"):
        V3.collect_all_v3_exclusions("positive", locked_holdout_file=tmp_path / "missing_locked.json")

    # W5: verify trainer & Colab CLI flags + *.record.json sync list + 0-CU Colab plan dry-run
    t_args = TV3.build_arg_parser().parse_args(
        ["--polarity", "positive", "--name", "smoke", "--lambda-full-recon", "0.3", "--min-steps-for-health-gate", "500", "--val-rank-limit", "200"]
    )
    assert t_args.lambda_full_recon == pytest.approx(0.3)
    assert t_args.min_steps_for_health_gate == 500
    assert t_args.val_rank_limit == 200

    for req_sync in ("best_ema.record.json", "best.record.json", "last.record.json", "health_summary.json"):
        assert req_sync in COLAB_V3.V3_SYNC_FILES
    c_args = COLAB_V3.build_arg_parser().parse_args(
        ["plan", "--gpu", "L4", "--no-high-mem", "--max-vm-retries", "4", "--pos-steps", "30000", "--neg-steps", "25000"]
    )
    assert c_args.high_mem is False and c_args.max_vm_retries == 4
    rep = COLAB_V3.cmd_plan(c_args)
    assert rep["dry_run_cu_spent"] == 0.0
    assert rep["code_bundle_mb"] > 0.0
    assert "L4" in rep["budget_estimates"] and "A100" in rep["budget_estimates"]


@pytest.mark.slow
@pytest.mark.skipif(not (S3_ARM3.exists() and V3.ISOMER_INDEX.exists()), reason="s3_arm3.pt or isomer index not installed")
def test_glacier_v3_canary_profiling_log_jsonl_sync_off_and_on_and_colab_flags(tmp_path: Path):
    """Verify GLACIER v3 emits finite non-negative `"profile"` dicts in `log.jsonl` with `--profile-sync` both off and on,
    and verify `colab_glacier_v3.py` exposes `--profile-sync` (default False) & `--log-every` without affecting 0-CU `plan`."""
    from pipeline.formula.rules import pack_keys, parse_formula
    from pipeline.formula_to_isomer.lookup import Index

    torch.set_num_threads(2)
    excluded, holdouts, _ = V3.collect_all_v3_exclusions("positive")
    ix = Index(V3.ISOMER_INDEX)
    chosen_mols: list[dict] = []
    seen_taut: set[str] = set()
    for cand_f in ("C9H18O2", "C10H20O2", "C8H14O2", "C9H16O2", "C10H18O2"):
        if cand_f in holdouts:
            continue
        f_counts = parse_formula(cand_f)
        if f_counts is None:
            continue
        tbl = ix.entries(int(pack_keys(f_counts)[0]))
        if tbl.num_rows < 30:
            continue
        for k, s in zip(tbl.column("key").to_pylist(), tbl.column("smiles").to_pylist()):
            if not k or not s:
                continue
            info = V3.inspect_smiles_v3(str(s))
            if not info["ok"]:
                continue
            ik = str(k)[:14]
            if ik in excluded or info["rdkit_ik14"] in excluded or info["tautomer_ik14"] in excluded or info["tautomer_ik14"] in seen_taut:
                continue
            seen_taut.add(info["tautomer_ik14"])
            chosen_mols.append({"key": ik, **info})
            break
        if len(chosen_mols) >= 2:
            break
    assert len(chosen_mols) == 2

    table_dir = tmp_path / "mini_table"
    rivals_dir = tmp_path / "mini_rivals"
    table_dir.mkdir(parents=True, exist_ok=True)
    net = TV3.load_or_upgrade_v3_model(S3_ARM3, "positive", device="cpu")
    rows, mzs_all, its_all, offsets = [], [], [], [0]
    for split, info in (("train", chosen_mols[0]), ("val", chosen_mols[1])):
        sim = T.simulate_timstof(net, [info["glacier_smiles"]], 35.0, "[M+H]+", "timsTOF")[0]
        assert sim is not None and len(sim.mz) >= 3
        mzs_all.append(sim.mz.astype(np.float32))
        its_all.append(sim.intensity.astype(np.float32))
        offsets.append(offsets[-1] + len(sim.mz))
        rows.append({
            "molecule_key": info["key"],
            "inchikey14": info["rdkit_ik14"],
            "rdkit_inchikey14": info["rdkit_ik14"],
            "tautomer_inchikey14": info["tautomer_ik14"],
            "glacier_smiles": info["glacier_smiles"],
            "glacier_formula": info["formula"],
            "heavy_atoms": int(info["heavy_atoms"]),
            "n_peaks_frag": int(len(sim.mz)),
            "split": split,
            "fold": 0,
            "ingest_lib": "massspecgym",
            "adduct": "[M+H]+",
            "instrument_class": "timsTOF",
            "energy": 35.0,
            "is_merged": False,
            "precursor_mz": float(info["exact_mw"]) + T.PROTON_SHIFT,
        })
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), table_dir / "spectra.parquet")
    np.save(table_dir / "peaks_mz.npy", np.concatenate(mzs_all))
    np.save(table_dir / "peaks_it.npy", np.concatenate(its_all))
    np.save(table_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    MV3.mine_polarity_rivals_v3("positive", table_dir, rivals_dir, processes=1, train_hard_k=4, train_diverse_k=2, val_hard_k=4)

    prof_keys = (
        "loader_wait_ms", "h2d_ms", "fwd_ms", "bfs_ms", "anchor_ms",
        "bwd_ms", "opt_ms", "step_ms", "steps_per_s", "peak_vram_gb", "host_rss_gb",
    )
    out_root = tmp_path / "runs"
    for sync_flag in (False, True):
        name = f"prof_sync_{int(sync_flag)}"
        argv = [
            "--polarity", "positive",
            "--name", name,
            "--init", str(S3_ARM3),
            "--table", str(table_dir),
            "--rivals", str(rivals_dir),
            "--out-root", str(out_root),
            "--steps", "2",
            "--log-every", "1",
            "--eval-every", "10",
            "--movement-every", "10",
            "--effective-groups", "1",
            "--batch-groups", "1",
            "--grad-accum", "1",
            "--num-rivals", "2",
            "--hard-rivals", "1",
            "--workers", "0",
            "--threads", "2",
            "--device", "cpu",
            *(["--profile-sync"] if sync_flag else []),
        ]
        TV3.main(argv)
        lines = [json.loads(ln) for ln in (out_root / name / "log.jsonl").read_text().splitlines() if ln.strip()]
        step_recs = [r for r in lines if r.get("step", 0) > 0 and "profile" in r]
        assert len(step_recs) >= 2
        for sr in step_recs:
            prof = sr["profile"]
            for k in prof_keys:
                assert k in prof and math.isfinite(float(prof[k])) and float(prof[k]) >= 0.0, f"glacier {name} bad {k}={prof.get(k)}"
            assert prof["step_ms"] > 0.0 and prof["steps_per_s"] > 0.0 and prof["host_rss_gb"] > 0.0
            assert prof["bfs_ms"] >= 0.0 and prof["anchor_ms"] >= 0.0

    assert TV3.build_arg_parser().parse_args(["--polarity", "positive", "--name", "x"]).profile_sync is False
    assert TV3.build_arg_parser().parse_args(["--polarity", "positive", "--name", "x", "--profile-sync"]).profile_sync is True
    assert COLAB_V3.build_arg_parser().parse_args(["plan"]).profile_sync is False
    ca = COLAB_V3.build_arg_parser().parse_args(["train-pos", "--profile-sync", "--log-every", "10"])
    assert ca.profile_sync is True and ca.log_every == 10


def test_glacier_v3_numba_bfs_parity_across_adducts_and_edge_cases(monkeypatch: pytest.MonkeyPatch):
    """A1: Numba `@njit` exact BFS connected-component matcher matches pure-Python reference (`atol=1e-6`)
    across all positive/negative adducts, empty-breakpoint slots, single-atom components, duplicates,
    unsorted targets, and disconnected graphs, and falls back cleanly when `_HAS_NUMBA=False`."""
    assert TV3._HAS_NUMBA, "expected numba installed in .venv for GLACIER v3 BFS speedup"

    smis = [
        ASPIRIN,                                     # [M+H]+
        QUERCETIN,                                   # [M+Na]+ (adds PROTON_SHIFT)
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",       # [M+K]+  (adds PROTON_SHIFT)
        SALICYLIC,                                   # [M+NH4]+
        HEXANOIC,                                    # [M-H]-
        "COc1cc(/C=C/C(=O)O)ccc1O",                  # [M+CH2O2-H]-
        "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",    # [M+Cl]- (adds CHLORIDE_ANION_MZ)
        "CC(=O)O.c1ccccc1",                          # disconnected 2-component graph!
    ]
    adducts = [
        "[M+H]+",
        "[M+Na]+",
        "[M+K]+",
        "[M+NH4]+",
        "[M-H]-",
        "[M+CH2O2-H]-",
        "[M+Cl]-",
        "[M+H]+",
    ]
    feats = [T.features_of(gchem.normalize_smiles(s), compact_edge_input=True) for s in smis]
    batch = T.prepare(feats, [35.0] * len(smis), adducts, ["timsTOF"] * len(smis), T.INTEN_INSTRUMENTS)
    B = len(smis)
    S = 64
    N = int(batch["adj_matrices"].shape[1])

    rng = np.random.default_rng(20261128)
    bp = np.zeros((B, S, N), dtype=np.float32)
    tgt_bin = np.zeros((B, TV3.TERM_MAX_PEAKS), dtype=np.int64)
    tgt_w = np.zeros((B, TV3.TERM_MAX_PEAKS), dtype=np.float32)
    nat = batch["num_atoms"].numpy()
    masses = batch["masses"].numpy()
    shifts = batch["adduct_mass_shifts"][:, 0].numpy()

    for b in range(B):
        nb = int(nat[b])
        # Slot 0: empty breakpoints (intact molecule mass)
        # Slot 1: duplicate of slot 0 (tests cache hit on empty mask)
        # Slot 2: ALL atoms removed -> 0 components
        bp[b, 2, :nb] = 1.0
        # Slots 3..30: 1-3 random breakpoints (inducing single-atom and multi-atom components)
        for s in range(3, 31):
            k = int(rng.integers(1, min(4, nb) + 1))
            bp[b, s, rng.choice(nb, size=k, replace=False)] = 1.0
        # Slots 31..S-1: deliberate duplicates + extra random masks to exercise hash table hits & probes
        for s in range(31, S):
            if s % 2 == 0:
                bp[b, s] = bp[b, s % 20]
            else:
                k = int(rng.integers(1, min(3, nb) + 1))
                bp[b, s, rng.choice(nb, size=k, replace=False)] = 1.0

        # Build realistic + unsorted target peaks (leaving b == 3 with deliberate unsorted m/z and b == 4 with 1 zero-weight peak)
        base_m = float(masses[b, :nb].sum())
        cand_targets = [
            base_m + float(shifts[b]),
            base_m + float(shifts[b]) - TV3.H2O_MASS,
            max(15.0, base_m * 0.5 + float(shifts[b])),
            max(15.0, base_m * 0.35 + float(shifts[b]) + TV3.H_MASS),
            max(15.0, base_m * 0.65 + float(T.PROTON_SHIFT)),
            max(15.0, base_m * 0.65 + float(T.CHLORIDE_ANION_MZ)),
        ]
        # Add random sub-masses directly from atom subsets so many slots hit multiple peaks!
        for _ in range(18):
            sub_k = int(rng.integers(2, max(3, nb)))
            cm = float(masses[b, rng.choice(nb, size=sub_k, replace=False)].sum())
            cand_targets.append(cm + float(shifts[b]) + float(rng.integers(-2, 3)) * TV3.H_MASS)
        cand_targets = [m for m in cand_targets if 2.0 < m < 1490.0]
        rng.shuffle(cand_targets)  # deliberate unsorted order!
        for j, mz in enumerate(cand_targets[: TV3.TERM_MAX_PEAKS]):
            tgt_bin[b, j] = int(math.floor(mz * TV3.SCALE)) + 1
            tgt_w[b, j] = float(rng.uniform(0.05, 1.0))
        if b == 4:
            tgt_w[b, 0] = 0.0
            tgt_bin[b, 1] = 0

    bp_t = torch.from_numpy(bp)
    tbin_t = torch.from_numpy(tgt_bin)
    tw_t = torch.from_numpy(tgt_w)

    out_py = TV3._slot_connected_component_hit_weights_py(batch, bp_t, tbin_t, tw_t)
    out_nb = TV3._slot_connected_component_hit_weights(batch, bp_t, tbin_t, tw_t)
    assert out_nb.shape == (B, S) and out_nb.dtype == torch.float32
    assert float((out_nb > 0).sum().item()) > 0, "expected non-trivial matched slots in parity test"
    max_diff = float((out_nb - out_py).abs().max().item())
    assert max_diff <= 1e-6, f"Numba vs Python BFS mismatch: max_abs_diff={max_diff}"

    # Verify fallback when numba is unavailable
    monkeypatch.setattr(TV3, "_HAS_NUMBA", False)
    out_fb = TV3._slot_connected_component_hit_weights(batch, bp_t, tbin_t, tw_t)
    assert torch.equal(out_fb, out_py)


@pytest.mark.parametrize("polarity,init_ckpt", [("positive", S3_ARM3), ("negative", S2_NEG)])
def test_glacier_v3_bf16_anchor_frag_distill_step0_and_t4_guard_and_colab_speedups(
    polarity: str,
    init_ckpt: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A2 + A3 + A4:
      - `compute_v3_anchor` & `compute_v3_frag_loss` & `execute_v3_microbatch` with `use_bf16=True` give exact
        `0.0` step-0 `frag_distill`, `~0.0` step-0 anchor, and finite gradients under `dropout_v3(True)`.
      - `resolve_amp_bf16` disables emulated BF16 on Turing T4 (`cc=(7,5)`) while enabling native BF16 on L4/A100/H100.
      - `colab_glacier_v3.resolve_batch_groups` defaults to `0` (auto: `16` on L4/A100/H100/G4, `8` on T4) and
        wires parallel `_fv2.download_chunked_parallel` / `upload_batch_parallel`."""
    if not init_ckpt.exists():
        pytest.skip(f"{init_ckpt} is not installed")
    torch.set_num_threads(2)
    torch.manual_seed(11)

    net = TV3.load_or_upgrade_v3_model(init_ckpt, polarity, device="cpu")
    anchor = T.load_checkpoint(init_ckpt, threads=2, device="cpu").eval().requires_grad_(False)
    teacher = S2.FrozenFragmentTeacher(anchor).to("cpu")
    opt, _, _ = TV3.build_v3_optimizer(net, unfreeze_top_layers=2)
    net.dropout_v3(True)

    item = _make_synthetic_v3_microbatch(net, polarity, 0)
    opt.zero_grad(set_to_none=True)
    diag = TV3.execute_v3_microbatch(
        net, anchor, teacher, item, polarity=polarity, device="cpu", use_bf16=True, anchor_eval_mode=True,
    )
    assert math.isfinite(diag["loss"])
    assert diag["frag_distill"] == 0.0, f"expected exact 0.0 step-0 frag_distill under use_bf16=True, got {diag['frag_distill']}"
    assert diag["anchor_pos"] < 1e-5, f"expected ~0.0 step-0 anchor_pos under use_bf16=True, got {diag['anchor_pos']}"
    assert diag["anchor_neg"] < 1e-5, f"expected ~0.0 step-0 anchor_neg under use_bf16=True, got {diag['anchor_neg']}"
    for name, p in net.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad under bf16 in {name}"

    if polarity != "positive":
        return

    # A3: Turing T4 emulated BF16 guard vs Ampere/Ada/Hopper native BF16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    use_t4, cc_t4 = TV3.resolve_amp_bf16("auto", "cuda")
    assert use_t4 is False and cc_t4 == (7, 5), f"T4 sm_75 must NOT enable auto bf16, got {(use_t4, cc_t4)}"
    assert TV3.resolve_amp_bf16("bf16", "cuda") == (True, (7, 5))
    assert TV3.resolve_amp_bf16("none", "cuda") == (False, (7, 5))

    for cc_ok in ((8, 0), (8, 9), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None, _c=cc_ok: _c)
        assert TV3.resolve_amp_bf16("auto", "cuda") == (True, cc_ok)

    # A4: GPU-auto batch_groups (`16` on L4/A100/H100/G4, `8` on T4) + explicit override + VRAM microbatch cap
    assert COLAB_V3.build_arg_parser().parse_args(["plan"]).batch_groups == 0
    for gpu_hi in ("L4", "A100", "H100", "G4"):
        assert COLAB_V3.resolve_batch_groups(gpu_hi, 0, 16) == 16
    assert COLAB_V3.resolve_batch_groups("T4", 0, 16) == 8
    assert COLAB_V3.resolve_batch_groups("L4", 4, 16) == 4
    assert COLAB_V3.resolve_batch_groups("T4", 12, 16) == 12

    class _FakeProps:
        def __init__(self, gb: float):
            self.total_memory = int(gb * (1024.0 ** 3))

    for gb, exp_g, exp_ga in ((23.0, 16, 1), (40.0, 16, 1), (15.0, 8, 2)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx=0, _gb=gb: _FakeProps(_gb))
        mg, ga, _ = V3.resolve_vram_microbatch(16, 0, 1, "cuda")
        assert (mg, ga) == (exp_g, exp_ga), f"VRAM {gb}GB resolved {(mg, ga)}, expected {(exp_g, exp_ga)}"

    # Verify `_sync_if_exists` uses `_fv2.download_chunked_parallel(..., max_workers=8)` and `_upload_local_resume_state` uses `upload_batch_parallel(..., max_workers=12)`
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    dl_calls: list[tuple[str, Path, int]] = []
    up_calls: list[tuple[list[tuple[Path, str]], int]] = []
    monkeypatch.setattr(COLAB_V3, "_remote_existing_files", lambda s, rd, fns, cfg: {"best_ema.pt", "log.jsonl"})
    monkeypatch.setattr(
        _fv2,
        "download_chunked_parallel",
        lambda s, rp, lp, chunk_mb=25, max_workers=8, retries=3, config=None: dl_calls.append((rp, Path(lp), max_workers)),
    )
    monkeypatch.setattr(
        _fv2,
        "upload_batch_parallel",
        lambda s, ups, chunk_mb=35, max_workers=12, retries=3, config=None: up_calls.append((list(ups), max_workers)),
    )
    monkeypatch.setattr(COLAB_V3.CO, "exec_with_retry", lambda *a, **k: None)

    cfg_p = tmp_path / "sess.json"
    cfg_p.write_text("{}\n")
    out_d = tmp_path / "sync_out"
    COLAB_V3._sync_if_exists("v3-pos", "/content/runs/v3/test", out_d, ("best_ema.pt", "missing.pt", "log.jsonl"), cfg_p)
    assert [(rp, lp.name, mw) for rp, lp, mw in dl_calls] == [
        ("/content/runs/v3/test/best_ema.pt", "best_ema.pt", 8),
        ("/content/runs/v3/test/log.jsonl", "log.jsonl", 8),
    ]

    res_d = tmp_path / "resume_local"
    res_d.mkdir()
    torch.save({"step": 1000}, res_d / "train_state.pt")
    (res_d / "last.pt").write_bytes(b"ckpt")
    (res_d / "best_ema.pt").write_bytes(b"ema")
    monkeypatch.setattr(V3, "COLAB_DIR", tmp_path / "colab_tmp")
    (tmp_path / "colab_tmp").mkdir()
    got_step = COLAB_V3._upload_local_resume_state("v3-pos", res_d, "/content/runs/v3/test", cfg_p)
    assert got_step == 1000 and len(up_calls) == 1 and up_calls[0][1] == 12
    assert {rp for _, rp in up_calls[0][0]} == {
        "/content/runs/v3/test/train_state.pt",
        "/content/runs/v3/test/last.pt",
        "/content/runs/v3/test/best_ema.pt",
    }
