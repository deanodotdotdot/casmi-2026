"""Unit tests for Stage 3 Contrastive Hard-Isomer Fine-Tuning (`glacier_stage3`).

Covers:
  1. Rival mining leakage exclusion (by key AND canonical RDKit InChIKey14), self-exclusion,
     and same-annotation-class anti-shortcut priority.
  2. Ragged InfoNCE contrastive loss exact math, tie handling, and gradients.
  3. Relative intensity anchor loss (exact 0 at parity, detects collapse & peak spraying).
  4. Frozen fragment stage + trainable intensity stage gradient flow on `TrainableGLACIER`
     (`FRAGMENT_STAGE` gets `grad is None`, `inten_root_module` + `inten_decoder` + `output_map` get finite non-zero grads).
  5. Checkpoint save/load strict parity (`TrainableGLACIER.load` + `simulate_timstof`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_stage3" / "scripts"))

import mine_rivals as MR  # noqa: E402
import stage3_train as S3  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    FRAGMENT_STAGE,
    INTEN_INSTRUMENTS,
    TrainableGLACIER,
    features_of,
    load_checkpoint,
    prepare,
    simulate_timstof,
)

from pipeline.paths import INPUTS  # noqa: E402


def _resolve_s2_ckpt() -> Path:
    shared = INPUTS / "simulator_timstof" / "stage2" / "s2_arm3" / "best.pt"
    if shared.exists():
        return shared
    installed = INPUTS / "glacier" / "s3_arm3.pt"
    if installed.exists():
        return installed
    return shared


S2_ARM3_CKPT = _resolve_s2_ckpt()
RELEASE_GLACIER_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"
RIVALS_DIR = ROOT / "build" / "glacier_stage3" / "rivals"


def test_select_rivals_leakage_and_same_class_priority():
    """Verify rival mining excludes forbidden keys/InChIKey14, excludes self, and prioritizes same annotation class."""
    from rdkit import Chem

    # C6H12O2 isomers (hexanoic acid, butyl acetate, ethyl butyrate, methyl pentanoate, propyl propanoate, 2-methylpentanoic acid, etc.)
    isomers = [
        ("POS_KEY_000001", "CCCCCC(=O)O", True),         # positive (annotated)
        ("ANN_RIV_000001", "CCCC(C)C(=O)O", True),       # annotated structural twin
        ("ANN_RIV_000002", "CCC(CC)C(=O)O", True),       # annotated twin 2
        ("ANN_RIV_000003", "CC(C)CCC(=O)O", True),       # annotated twin 3
        ("EXCL_BY_KEY001", "CCCCOC(=O)C", True),         # excluded by key
        ("EXCL_BY_IK14_X", "CCCOC(=O)CC", True),         # excluded ONLY by canonical RDKit InChIKey14!
        ("PUB_RIV_000001", "CCOC(=O)CCC", False),        # PubChem-only
        ("PUB_RIV_000002", "COC(=O)CCCC", False),        # PubChem-only
        ("PUB_RIV_000003", "CC(C)OC(=O)CC", False),      # PubChem-only
        ("SELF_DUP_ALIAS", "CCCCCC(=O)O", True),         # duplicate SMILES of positive under a different key
    ]
    pos_mol = Chem.MolFromSmiles(isomers[0][1])
    pos_ik14 = Chem.MolToInchiKey(pos_mol)[:14]
    excl_ik14_mol = Chem.MolFromSmiles("CCCOC(=O)CC")
    excl_ik14 = Chem.MolToInchiKey(excl_ik14_mol)[:14]

    excluded = frozenset({"EXCL_BY_KEY001", excl_ik14})
    mols = [("POS_KEY_000001", pos_ik14, isomers[0][1], "train", True)]
    tr_rows, va_rows = MR.select_rivals_for_formula(
        formula="C6H12O2",
        mols=mols,
        cand_keys=[x[0] for x in isomers],
        cand_smis=[x[1] for x in isomers],
        cand_ann=np.array([x[2] for x in isomers], dtype=bool),
        cand_chg=[0] * len(isomers),
        excluded=excluded,
        train_hard_k=3,
        train_diverse_k=2,
        val_hard_k=5,
    )
    assert len(va_rows) == 0
    picked_keys = {r["rival_key"] for r in tr_rows}
    picked_iks = {r["rival_inchikey14"] for r in tr_rows}
    picked_smis = {r["rival_glacier_smiles"] for r in tr_rows}

    # Zero leakage & zero self-match
    assert "EXCL_BY_KEY001" not in picked_keys
    assert "EXCL_BY_IK14_X" not in picked_keys
    assert excl_ik14 not in picked_iks
    assert "POS_KEY_000001" not in picked_keys
    assert "SELF_DUP_ALIAS" not in picked_keys
    assert pos_ik14 not in picked_iks
    assert isomers[0][1] not in picked_smis

    # All 3 hard slots MUST be filled by the 3 same-class annotated rivals!
    hard_rows = [r for r in tr_rows if r["slot_type"] == "hard"]
    assert len(hard_rows) == 3
    assert all(r["same_class"] for r in hard_rows)
    assert {r["rival_key"] for r in hard_rows} == {"ANN_RIV_000001", "ANN_RIV_000002", "ANN_RIV_000003"}

    # Diverse slots backfill cleanly from remaining PubChem-only isomers
    div_rows = [r for r in tr_rows if r["slot_type"] == "diverse"]
    assert len(div_rows) == 2
    assert {r["rival_key"] for r in div_rows} <= {"PUB_RIV_000001", "PUB_RIV_000002", "PUB_RIV_000003"}


def test_contrastive_group_loss_exact_and_grads():
    """Verify ragged InfoNCE exact value, diagnostics, and gradient sign on positive vs rivals."""
    scores = torch.tensor([0.80, 0.70, 0.50, 0.40, 0.60, 0.60], dtype=torch.float32, requires_grad=True)
    offsets = torch.tensor([0, 3, 6], dtype=torch.long)
    tau = 0.05
    loss, diag = S3.contrastive_group_loss(scores, offsets, tau=tau)

    # Exact manual check
    l0 = -torch.nn.functional.log_softmax(scores[0:3] / tau, dim=0)[0]
    l1 = -torch.nn.functional.log_softmax(scores[3:6] / tau, dim=0)[0]
    expected = 0.5 * (l0 + l1)
    assert math.isclose(float(loss.item()), float(expected.item()), rel_tol=1e-6)
    assert diag["n_groups"] == 2
    assert math.isclose(diag["group_win"], 0.5, rel_tol=1e-6)  # group 0 wins 1.0, group 1 wins 0.0
    assert math.isclose(diag["group_top1"], 0.5, rel_tol=1e-6)

    loss.backward()
    g = scores.grad.detach().numpy()
    assert np.all(np.isfinite(g))
    # Positive gradients must be negative (pushing positive score UP); rival gradients must be positive (pushing DOWN)
    assert g[0] < 0 and g[3] < 0
    assert g[1] > 0 and g[2] > 0 and g[4] > 0 and g[5] > 0
    # Harder group (group 1, where rivals beat positive) gets stronger gradient magnitude than easy group (group 0)
    assert abs(g[3]) > abs(g[0])


def test_relative_intensity_anchor_properties():
    """Verify relative MSE anchor is 0 at parity, ~1 on collapse, and penalizes peak spraying."""
    ref = torch.zeros((2, 100), dtype=torch.float32)
    ref[0, [5, 10, 20]] = torch.tensor([0.8, 0.4, 0.2])
    ref[1, [3, 7]] = torch.tensor([0.5, 0.5])
    valid = torch.ones((2, 100), dtype=torch.bool)

    # Exact parity -> ~0 (within 1e-6 cosine epsilon)
    same = S3.relative_intensity_anchor(ref.clone(), ref, valid)
    assert torch.allclose(same, torch.zeros(2), atol=1e-5)

    # Total collapse -> >= 1.0 (cos drops to 0 + log-norm penalty)
    zero = S3.relative_intensity_anchor(torch.zeros_like(ref), ref, valid)
    assert torch.all(zero > 0.99)

    # Peak spraying on inactive slots -> strong penalty (> 0.5)
    sprayed = ref.clone()
    sprayed[0, 30:80] = 0.15
    sp_loss = S3.relative_intensity_anchor(sprayed, ref, valid)
    assert float(sp_loss[0].item()) > 0.5


@pytest.mark.slow
def test_stage3_gradient_flow_frozen_fragments_and_checkpoint_parity(tmp_path: Path):
    """Verify Stage 3 keeps FRAGMENT_STAGE frozen while flowing finite gradients to inten_root_module & inten_decoder."""
    import copy

    if S2_ARM3_CKPT.exists():
        net = TrainableGLACIER.load(S2_ARM3_CKPT, device="cpu")
        anchor = TrainableGLACIER.load(S2_ARM3_CKPT, device="cpu")
    elif RELEASE_GLACIER_CKPT.exists():
        net = TrainableGLACIER.from_release(RELEASE_GLACIER_CKPT, losses=("H2O", "2H2O"), own_encoder=True)
        anchor = copy.deepcopy(net)
    else:
        pytest.skip(f"neither s2_arm3 ({S2_ARM3_CKPT}) nor release GLACIER ({RELEASE_GLACIER_CKPT}) is present")
    anchor.eval().requires_grad_(False)

    opt, params = S3.make_stage3_optimizer(net, inten_enc_lr=5e-6, inten_dec_lr=1.5e-5, gate_lr=5e-4, weight_decay=1e-4)
    net.dropout(True)

    # Group of 1 positive + 2 constitutional isomers (C6H12O2)
    smis = ["CCCCCC(=O)O", "CCCC(C)C(=O)O", "CCC(CC)C(=O)O"]
    feats = [features_of(s, compact_edge_input=True) for s in smis]
    batch = prepare(feats, [35.0] * 3, ["[M+H]+"] * 3, ["timsTOF"] * 3, net.inten_instruments)

    # Synthetic fragment target peaks below precursor (~117.09 - 1.5 = 115.59 Da)
    cut_bin = torch.tensor([int(math.floor(115.5 * S3.SCALE)) + 1] * 3, dtype=torch.long)
    tgt_bin = torch.zeros((3, S3.TERM_MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((3, S3.TERM_MAX_PEAKS), dtype=torch.float32)
    for m_idx, mz_val in enumerate([57.07, 73.03, 99.08]):
        tgt_bin[:, m_idx] = int(math.floor(mz_val * S3.SCALE)) + 1
        tgt_w[:, m_idx] = 1.0 / math.sqrt(3.0)

    prop = net.proposals(batch)
    masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
    scores = S3.fragment_cosine_sim(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
    rank_loss, _ = S3.contrastive_group_loss(scores, torch.tensor([0, 3]), tau=0.05)
    recon_loss = 1.0 - scores[0]
    with torch.no_grad():
        _, inten_s2, _, _ = anchor.spectrum_rows(batch, prop=prop)
    anc = S3.relative_intensity_anchor(inten, inten_s2, valid_pos)
    assert float(anc.max().item()) < 0.5  # dropout on, still close to anchor

    loss = rank_loss + recon_loss + 0.25 * anc[0] + 0.10 * anc[1:].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()

    # Every FRAGMENT_STAGE parameter must be frozen with grad is None
    for name, p in net.named_parameters():
        top = name.split(".")[0]
        if top in FRAGMENT_STAGE:
            assert not p.requires_grad, f"{name} should be frozen"
            assert p.grad is None, f"{name} unexpectedly received a gradient"

    # Intensity stage (including inten_root_module and output_map) must receive finite non-zero gradients
    enc_grad_norm = sum(float(p.grad.norm().item()) for n, p in net.named_parameters() if n.startswith("inten_root_module.") and p.grad is not None)
    dec_grad_norm = sum(float(p.grad.norm().item()) for n, p in net.named_parameters() if n.startswith(("inten_decoder.", "output_map.")) and p.grad is not None)
    assert math.isfinite(enc_grad_norm) and enc_grad_norm > 0.0
    assert math.isfinite(dec_grad_norm) and dec_grad_norm > 0.0

    # Save/load round-trip parity via vendored loader & simulate_timstof
    opt.step()
    ckpt_out = tmp_path / "s3_test.pt"
    net.eval()
    net.save(ckpt_out, {"step": 1})
    reloaded = load_checkpoint(ckpt_out, device="cpu")
    sim_a = simulate_timstof(net, ["CCCCCC(=O)O"], 35.0, instrument="timsTOF", device="cpu")[0]
    sim_b = simulate_timstof(reloaded, ["CCCCCC(=O)O"], 35.0, instrument="timsTOF", device="cpu")[0]
    assert sim_a is not None and sim_b is not None
    assert np.allclose(sim_a.mz, sim_b.mz, atol=1e-7)
    assert np.allclose(sim_a.intensity, sim_b.intensity, atol=1e-7)


def test_mined_rivals_zero_leakage_if_built():
    """If Stage 3 rivals have been mined on disk, assert mine_record.json reports 0 leakage across all checks."""
    rec_path = RIVALS_DIR / "mine_record.json"
    if not rec_path.exists():
        pytest.skip("rivals not built yet")
    import json
    rec = json.loads(rec_path.read_text())
    audit = rec["zero_leakage_audit"]
    assert all(v == 0 for v in audit.values()), f"Non-zero leakage in mine_record.json: {audit}"
    assert rec["train_coverage"]["ge_5"] > 150000
    assert rec["val_coverage"]["ge_5"] > 3000
