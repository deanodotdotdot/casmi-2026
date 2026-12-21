"""Unit, parity, gradient-flow, leakage and smoke tests for the timsTOF GLACIER simulator design."""
from __future__ import annotations

import json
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
SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import common as SC  # noqa: E402
import train as TR  # noqa: E402
import evaluate_gate as EG  # noqa: E402
import pipeline.glacier as G  # noqa: E402
from pipeline.glacier import timstof as T  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402

SAMPLE_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin (C,H,O-only)
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine (N-containing)
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose (glycoside / sugar)
    "O=C(O)C(O)C(O)C(=O)O",  # tartaric acid (small C,H,O)
]


# ------------------------------------------------------------------------------------------------ step-0 parity


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_step0_bit_identical_parity_published_arm1_arm2_arm3():
    """Published loader, Arm 1 (token_mapper 3-class), Arm 2 (+H2O/2H2O zero-gated), and Arm 3 (own_encoder)
    all match vendored CheckpointGLACIER bit-for-bit at step 0 on Orbitrap, QTOF, and timsTOF (timsTOF == QTOF)."""
    torch.set_num_threads(2)
    ref = G.load(G.CHECKPOINT, threads=2)
    pub = T.load_checkpoint(G.CHECKPOINT, threads=2)
    arm1 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=(), own_encoder=False)
    arm2 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=False)
    arm3 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True)

    for inst_ref, inst_new in (("QTOF", "QTOF"), ("QTOF", "timsTOF"), ("Orbitrap", "Orbitrap")):
        for energy in (20.0, 35.0, 60.0):
            s_ref = G.simulate(ref, SAMPLE_SMILES, energy, "[M+H]+", inst_ref, batch_size=4)
            s_pub = T.simulate_timstof(pub, SAMPLE_SMILES, energy, "[M+H]+", inst_ref, batch_size=4)
            s_a1 = T.simulate_timstof(arm1, SAMPLE_SMILES, energy, "[M+H]+", inst_new, batch_size=4)
            s_a2 = T.simulate_timstof(arm2, SAMPLE_SMILES, energy, "[M+H]+", inst_new, batch_size=4)
            s_a3 = T.simulate_timstof(arm3, SAMPLE_SMILES, energy, "[M+H]+", inst_new, batch_size=4)
            for j in range(len(SAMPLE_SMILES)):
                for label, sim in (("pub", s_pub[j]), ("arm1", s_a1[j]), ("arm2", s_a2[j]), ("arm3", s_a3[j])):
                    assert np.array_equal(sim.mz, s_ref[j].mz), f"{label} mz mismatch ({inst_new}, {energy})"
                    assert np.array_equal(sim.intensity, s_ref[j].intensity), f"{label} intensity mismatch ({inst_new}, {energy})"
                    assert np.array_equal(sim.rows_mz, s_ref[j].rows_mz), f"{label} positive rows_mz mismatch"
                    assert np.array_equal(sim.rows_intensity, s_ref[j].rows_intensity), f"{label} positive rows_intensity mismatch"


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_checkpoint_save_load_roundtrip_arms(tmp_path):
    """Arm 1, Arm 2, and Arm 3 save/load cleanly with strict=True and identical outputs."""
    for name, losses, own in (("arm1", (), False), ("arm2", ("H2O", "2H2O"), False), ("arm3", ("H2O", "2H2O"), True)):
        net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=losses, own_encoder=own)
        p = tmp_path / f"{name}.pt"
        net.save(p, {"arm": name})
        loaded = T.load_checkpoint(p, threads=2)
        assert loaded.losses == losses and loaded.own_encoder == own and loaded.inten_instruments == T.INTEN_INSTRUMENTS
        a = T.simulate_timstof(net, SAMPLE_SMILES[:2], 35.0, instrument="timsTOF")[0]
        b = T.simulate_timstof(loaded, SAMPLE_SMILES[:2], 35.0, instrument="timsTOF")[0]
        assert np.array_equal(a.mz, b.mz) and np.array_equal(a.intensity, b.intensity)


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_gradient_flow_and_frozen_fragment_stage_arm1_arm2_arm3():
    """Verify gradients flow into token_mapper's 3 new instrument columns, Arm 2's output_ext_gate & output_map_ext,
    and Arm 3's inten_root_module, while root_module & fragment_decoder stay completely frozen."""
    torch.set_num_threads(2)
    smi = SAMPLE_SMILES[0]  # aspirin
    feats = [T.features_of(smi)]
    batch = T.prepare(feats, [40.0], ["[M+H]+"], ["timsTOF"])

    # Synthetic target containing an exact -H2O valid mass from Arm 2 so water gate is strongly stimulated
    arm2 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=False)
    base_masses = arm2.valid_candidate_masses(batch, extra_losses=())[0]
    water_masses = arm2.valid_candidate_masses(batch, extra_losses=("H2O", "2H2O"))[0]
    # Find masses exclusive to water losses
    diff_m = [m for m in water_masses if len(base_masses) == 0 or np.min(np.abs(base_masses - m)) > 0.05]
    assert len(diff_m) > 0, "expected unique -H2O/-2H2O candidate masses for aspirin"
    tgt_mzs = np.sort(np.array(diff_m[:5], dtype=np.float64))
    tgt_bin = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.float32)
    tgt_bin[0, : len(tgt_mzs)] = torch.from_numpy(np.floor(tgt_mzs * TR.SCALE).astype(np.int64) + 1)
    tgt_w[0, : len(tgt_mzs)] = 1.0 / np.sqrt(len(tgt_mzs))
    cut_bin = torch.tensor([int(np.floor(181.0 * TR.SCALE)) + 1], dtype=torch.long)

    # Save frozen parameter snapshots
    root_w_before = arm2.root_module.graph_node_feature.atom_encoder.weight.detach().clone()
    frag_w_before = arm2.frag_card_mapper.weight.detach().clone()

    opt, params = TR.make_optimizer(arm2, lr=5e-4, encoder_lr=1e-4, gate_lr=5e-2, weight_decay=1e-4)
    arm2.dropout(False)
    losses_hist = []
    for _ in range(4):
        m, it, vp, _ = arm2.spectrum_rows(batch)
        loss = TR.spectrum_loss(m, it, vp, cut_bin, tgt_bin, tgt_w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses_hist.append(float(loss.item()))

    # Frozen fragment stage must be byte-for-byte unchanged
    assert torch.equal(arm2.root_module.graph_node_feature.atom_encoder.weight, root_w_before)
    assert torch.equal(arm2.frag_card_mapper.weight, frag_w_before)
    # New token_mapper timsTOF column (index 857) must have moved!
    assert arm2.token_mapper.weight[:, 857].detach().abs().max().item() > 0.0
    # Arm 2 water gate and output_map_ext must have opened and reduced loss!
    assert arm2.output_ext_gate.detach().abs().max().item() > 0.0
    assert arm2.output_map_ext.weight.detach().abs().max().item() > 0.0
    assert losses_hist[-1] < losses_hist[0], f"loss did not drop: {losses_hist}"

    # Arm 3: inten_root_module trains (including is_timstof col 179) while root_module stays frozen
    arm3 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=(), own_encoder=True)
    r3_before = arm3.root_module.graph_node_feature.atom_encoder.weight.detach().clone()
    opt3, _ = TR.make_optimizer(arm3, lr=1e-4, encoder_lr=1e-3, gate_lr=1e-2, weight_decay=1e-4)
    # Use aspirin's real base fragment peaks (121.0284, 163.0390) so Arm 3 without losses has nonzero matched gradient
    base_tgt_bin = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.long)
    base_tgt_w = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.float32)
    base_mzs = np.array([121.0284, 163.0390], dtype=np.float64)
    base_tgt_bin[0, :2] = torch.from_numpy(np.floor(base_mzs * TR.SCALE).astype(np.int64) + 1)
    base_tgt_w[0, :2] = 1.0 / np.sqrt(2.0)
    m, it, vp, _ = arm3.spectrum_rows(batch)
    TR.spectrum_loss(m, it, vp, cut_bin, base_tgt_bin, base_tgt_w).mean().backward()
    opt3.step()
    assert torch.equal(arm3.root_module.graph_node_feature.atom_encoder.weight, r3_before)
    assert arm3.inten_root_module.graph_node_feature.atom_encoder.weight[:, 179].detach().abs().max().item() > 0.0


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_valid_candidate_masses_excludes_invalid_h_shifts_and_bitmask_roundtrip():
    """Verify valid_candidate_masses excludes ~valid_pos H-shifts (fixing loss_coverage.py bug) and bitmask pack/unpack is exact."""
    net = T.load_checkpoint(G.CHECKPOINT, threads=2)
    batch = T.prepare([T.features_of(SAMPLE_SMILES[0])], [35.0], ["[M+H]+"], ["QTOF"], net.inten_instruments)
    prop = net.proposals(batch)
    # Bitmask roundtrip
    bms = T.pack_fragments_bitmask(prop["fragments"], prop["counts"], batch["num_atoms"])
    fr2, c2 = T.unpack_fragments_bitmask(bms, batch["num_atoms"], "cpu")
    assert torch.equal(fr2, prop["fragments"]) and torch.equal(c2, prop["counts"])

    # Valid candidate masses must match positive-intensity rows exactly (no invalid ~valid_pos masses!)
    m, it, vp, cnt = net.spectrum_rows(batch, prop=prop)
    valid_m = net.valid_candidate_masses(batch, prop=prop, extra_losses=())[0]
    pos_m = np.sort(np.unique(m[0][it[0] > 0].numpy()))
    assert np.allclose(valid_m, pos_m, atol=1e-9)
    # Must be strictly fewer than naive (m > 0) which included invalid H-shifts
    naive_m = np.sort(np.unique(m[0][m[0] > 0].numpy()))
    assert len(valid_m) < len(naive_m)


# ------------------------------------------------------------------------------------------------ metrics & guards


def test_spectrum_loss_zero_mass_and_upper_limit_guards():
    """Zero-clamped masses and bins >= 150000 never leak into spectrum_loss."""
    masses = torch.tensor([[0.0, 100.0, 1505.0]], dtype=torch.float64)
    inten = torch.tensor([[0.9, 0.5, 0.8]], dtype=torch.float32, requires_grad=True)
    valid_pos = torch.tensor([[True, True, True]])
    cut_bin = torch.tensor([149999], dtype=torch.long)
    tgt_bin = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.float32)
    tgt_bin[0, 0] = int(np.floor(100.0 * TR.SCALE)) + 1
    tgt_w[0, 0] = 1.0
    loss = TR.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
    # Only the 100.0 Da peak should survive -> cosine ~ 1.0 -> loss ~ 0.0
    assert float(loss.item()) < 1e-3


def test_nonneg_tanh_recovers_from_nonpositive_values():
    """Regression test: _NonnegTanh passes right subgradient when x <= 0 and grad_out < 0 so Arm 2 gates cannot die."""
    x = torch.tensor([-0.05, 0.0, 0.2], requires_grad=True)
    y = T._NonnegTanh.apply(x)
    assert y[0].item() == 0.0 and y[1].item() == 0.0 and y[2].item() > 0.0
    (-y).sum().backward()
    assert x.grad[0].item() == pytest.approx(-1.0)
    assert x.grad[1].item() == pytest.approx(-1.0)
    assert x.grad[2].item() < 0.0
    # Positive grad_out at x <= 0 should NOT push x further negative
    x2 = torch.tensor([-0.05, 0.0], requires_grad=True)
    T._NonnegTanh.apply(x2).sum().backward()
    assert x2.grad[0].item() == 0.0 and x2.grad[1].item() == 0.0


def test_cosines_proxy_parity_with_simulated_py_and_separation_ties():
    """common.py's term_peaks & cosine_against_sim match pipeline.isomer_rank.simulated exactly across all 8 adducts."""
    rng = np.random.default_rng(7)
    for adduct in SC.FAMILY:
        mz = np.sort(rng.uniform(50.0, 400.0, 80))
        it = rng.uniform(0.001, 1.0, 80)
        pmz = 320.0
        ref = SIM.comparable(mz, it, pmz, adduct)
        mine = SC.term_peaks(mz, it, pmz, adduct)
        assert (ref is None) == (mine is None)
        if ref is None:
            continue
        smz = np.sort(rng.uniform(50.0, 400.0, 120))
        sit = rng.uniform(0.01, 1.0, 120)
        shift = -2.0 * SC.PROTON if SC.FAMILY[adduct] == "N" else 0.0
        assert SC.cosine_against_sim(mine[0], mine[1], mine[2], smz, sit, shift=shift) == pytest.approx(
            SIM.candidate_cosine([ref], smz, sit), abs=1e-12
        )

    # Separation tie handling: 1 better, 2 tied, 2 worse -> win_rate = (2 + 1) / 5 = 0.6; tied at ranks 2,3,4 -> mean(1/2,1/3,1/4)
    win, mrr = SC.separation_metrics(0.5, np.array([0.8, 0.5, 0.5, 0.2, 0.1]))
    assert win == pytest.approx(0.6)
    assert mrr == pytest.approx((1 / 2 + 1 / 3 + 1 / 4) / 3)
    # Coverage empty guard
    assert SC.coverage_forward(np.array([100.0]), np.array([1.0]), np.zeros(0)) == 0.0
    assert SC.coverage_reverse(np.zeros(0), np.zeros(0), np.array([100.0])) == 0.0
    # Chemistry classifiers
    assert SC.is_cho_only("CC(=O)Oc1ccccc1C(=O)O") and not SC.is_cho_only("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    assert SC.is_glycoside("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O") and not SC.is_glycoside("CC(=O)Oc1ccccc1C(=O)O")


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_tiny_cpu_train_resume_and_eval_smoke(tmp_path):
    """End-to-end CPU smoke test: synthetic table -> train 2 steps -> resume 2 steps -> evaluate_gate."""
    tdir = tmp_path / "table"
    tdir.mkdir()
    rows = []
    mz_parts, it_parts, offs = [], [], [0]
    for i, s in enumerate(SAMPLE_SMILES):
        gs = G._chem.normalize_smiles(s)
        pmz = 181.05 + 10.0 * i
        mz = np.array([80.0 + i, 121.0284, 163.0390, pmz - 0.001], dtype=np.float64)
        it = np.array([0.2, 1.0, 0.5, 0.3], dtype=np.float32)
        mz_parts.append(mz)
        it_parts.append(it)
        offs.append(offs[-1] + len(mz))
        rows.append({
            "observation_key": f"obs_{i}",
            "ingest_lib": "enveda-180" if i % 2 == 0 else "mona",
            "molecule_key": f"KEY{i:011d}",
            "inchikey14": f"KEY{i:011d}",
            "glacier_smiles": gs,
            "glacier_formula": G._chem.form_from_smi(gs),
            "instrument_class": "timsTOF" if i % 2 == 0 else "Orbitrap",
            "energy": 40.0,
            "precursor_mz": pmz,
            "heavy_atoms": 13,
            "cho_only": SC.is_cho_only(gs),
            "is_glycoside": SC.is_glycoside(gs),
            "in_massspecgym": False,
            "n_peaks_full": len(mz),
            "n_peaks_frag": len(mz) - 1,
            "split": "val" if i == 3 else "train",
            "fold": -1 if i == 3 else i % 5,
        })
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), tdir / "spectra.parquet")
    np.save(tdir / "peaks_mz.npy", np.concatenate(mz_parts))
    np.save(tdir / "peaks_it.npy", np.concatenate(it_parts))
    np.save(tdir / "offsets.npy", np.array(offs, dtype=np.int64))

    runs_dir = tmp_path / "runs"
    # Run 2 steps
    r1 = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS / "train.py"),
            "--name", "smoke", "--table", str(tdir), "--out-root", str(runs_dir),
            "--release-ckpt", str(G.CHECKPOINT), "--losses", "H2O", "2H2O",
            "--steps", "2", "--batch", "2", "--workers", "0", "--threads", "2",
            "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert r1.returncode == 0, r1.stderr[-2000:]
    assert (runs_dir / "smoke" / "best.pt").exists() and (runs_dir / "smoke" / "train_state.pt").exists()

    # Resume to step 4
    r2 = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS / "train.py"),
            "--name", "smoke", "--table", str(tdir), "--out-root", str(runs_dir),
            "--resume", str(runs_dir / "smoke"),
            "--steps", "4", "--batch", "2", "--workers", "0", "--threads", "2",
            "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert (runs_dir / "smoke" / "step_4.pt").exists()

    # Also test tiny gate simulation (baseline + Stage 0 diagnostics + candidate + parity_cpu + evaluate_gate)
    gdir = tmp_path / "gate"
    gdir.mkdir()
    g_smis = [G._chem.normalize_smiles(s) for s in SAMPLE_SMILES[:2]]
    mols = pd.DataFrame([
        {
            "gate_mol_id": "group_a:m0", "group": "group_a", "source_dataset": "enveda-180",
            "source_molecule_id": "m0", "molecule_key": "MKEY0000000000", "inchikey14": "MKEY0000000000",
            "answer_smiles": g_smis[0], "glacier_smiles": g_smis[0], "glacier_formula": G._chem.form_from_smi(g_smis[0]),
            "answer_formula_key": -1, "in_massspecgym": False, "cho_only": True, "is_glycoside": False,
            "fold": "holdout", "nearest_train_tanimoto": 0.35,
        }
    ])
    mh = pd.DataFrame([
        {
            "gate_mol_id": "group_a:m0", "group": "group_a", "spectrum_id": "s0", "adduct": "[M+H]+",
            "instrument_class": "timsTOF", "energies": [40.0], "is_merged": False, "precursor_mz": 181.05,
            "ms2_mzs": [121.0284, 163.0390, 181.049], "ms2_normalized_intensities": [1.0, 0.5, 0.2],
        }
    ])
    proxy = pd.DataFrame(columns=mh.columns)
    rivals = pd.DataFrame([
        {
            "gate_mol_id": "group_a:m0", "group": "group_a", "rival_set": "hard", "rival_rank": 1,
            "rival_key": "RKEY0000000001", "rival_inchikey14": "RKEY0000000001",
            "rival_smiles": g_smis[1], "rival_glacier_smiles": g_smis[1], "tanimoto": 0.4,
        }
    ])
    sl = pd.DataFrame(columns=["gate_mol_id", "group", "rival_set", "rival_rank", "rival_key", "rival_smiles", "rival_glacier_smiles", "tanimoto", "capture_score", "capture_raw_glacier"])
    manifest = pd.DataFrame([
        {"glacier_smiles": g_smis[0], "energy": 40.0, "instrument": "QTOF", "heavy_atoms": 13, "need_baseline": True, "need_candidate": False},
        {"glacier_smiles": g_smis[0], "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 13, "need_baseline": True, "need_candidate": False},
        {"glacier_smiles": g_smis[1], "energy": 40.0, "instrument": "QTOF", "heavy_atoms": 14, "need_baseline": True, "need_candidate": False},
        {"glacier_smiles": g_smis[1], "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 14, "need_baseline": True, "need_candidate": False},
        {"glacier_smiles": g_smis[0], "energy": 40.0, "instrument": "timsTOF", "heavy_atoms": 13, "need_baseline": False, "need_candidate": True},
        {"glacier_smiles": g_smis[0], "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 13, "need_baseline": False, "need_candidate": True},
        {"glacier_smiles": g_smis[1], "energy": 40.0, "instrument": "timsTOF", "heavy_atoms": 14, "need_baseline": False, "need_candidate": True},
        {"glacier_smiles": g_smis[1], "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 14, "need_baseline": False, "need_candidate": True},
    ])
    parity = pd.DataFrame([
        {"gate_mol_id": "group_a:m0", "group": "group_a", "glacier_smiles": g_smis[0], "energy": 40.0, "instrument_baseline": "QTOF", "instrument_candidate": "timsTOF"}
    ])
    for name, df_w in (("molecules.parquet", mols), ("spectra_mh.parquet", mh), ("spectra_proxy.parquet", proxy),
                       ("rivals_index.parquet", rivals), ("rivals_shortlist.parquet", sl), ("sim_manifest.parquet", manifest),
                       ("parity_sample.parquet", parity)):
        pq.write_table(pa.Table.from_pandas(df_w, preserve_index=False), gdir / name)

    base_out = tmp_path / "base_eval"
    cand_out = tmp_path / "cand_eval"
    for cmd in (
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "simulate", "--ckpt", str(G.CHECKPOINT), "--mode", "baseline",
         "--gate", str(gdir), "--out", str(base_out), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2", "--stage0-diagnostics"],
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "parity_cpu", "--ckpt", str(G.CHECKPOINT), "--run-dir", str(base_out), "--threads", "2"],
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "simulate", "--ckpt", str(runs_dir / "smoke" / "last.pt"), "--mode", "candidate",
         "--gate", str(gdir), "--out", str(cand_out), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2"],
        [sys.executable, "-I", str(SCRIPTS / "evaluate_gate.py"), "--gate", str(gdir), "--baseline", str(base_out),
         "--out-md", str(tmp_path / "stage0.md"), "--out-json", str(tmp_path / "stage0.json")],
        [sys.executable, "-I", str(SCRIPTS / "evaluate_gate.py"), "--gate", str(gdir), "--baseline", str(base_out), "--candidate", str(cand_out),
         "--out-md", str(tmp_path / "stage1.md"), "--out-json", str(tmp_path / "stage1.json")],
    ):
        rr = subprocess.run(cmd, capture_output=True, text=True)
        assert rr.returncode == 0, f"{cmd[2]} failed:\n{rr.stderr[-2000:]}"

    p_cpu = json.loads((base_out / "parity_cpu.json").read_text())
    assert p_cpu["same_peak_positions"] == 1 and p_cpu["min_gpu_cpu_cosine"] > 0.999999
    assert (base_out / "explained_intensity_per_spectrum.parquet").exists()
    assert (tmp_path / "stage0.md").exists() and (tmp_path / "stage1.md").exists()


# ------------------------------------------------------------------------------------------------ live zero-leakage check


@pytest.mark.skipif(
    not (SC.TABLE_DIR / "spectra.parquet").exists() or not (SC.GATE_DIR / "molecules.parquet").exists(),
    reason="Stage 0 table and gate have not been built in this worktree yet",
)
def test_stage0_built_table_and_gate_zero_leakage():
    """Verify zero molecule_key, zero inchikey14, and zero formula leakage across train, val, Gate A/A-CHO/B/C,
    exclude_keys, exclude_alias_keys, final_slice_t1, CASMI 2017/2022, and placeholder_answers."""
    import build_table as BT

    excl_blocks, _ = BT.load_all_exclusions()
    tv = pd.read_parquet(SC.TABLE_DIR / "spectra.parquet", columns=["split", "fold", "molecule_key", "inchikey14", "glacier_formula", "heavy_atoms", "instrument_class"])
    gm = pd.read_parquet(SC.GATE_DIR / "molecules.parquet")

    assert (tv["heavy_atoms"] <= 100).all()
    assert set(tv["instrument_class"].unique()) <= {"Orbitrap", "QTOF", "timsTOF"}

    tr = tv[tv["split"] == "train"]
    va = tv[tv["split"] == "val"]
    tr_b = set(tr["molecule_key"].str.slice(0, 14)) | set(tr["inchikey14"].str.slice(0, 14))
    va_b = set(va["molecule_key"].str.slice(0, 14)) | set(va["inchikey14"].str.slice(0, 14))
    tr_f = set(tr["glacier_formula"])
    va_f = set(va["glacier_formula"])

    assert not (tr_b & excl_blocks), "train leaks mandatory exclusions"
    assert not (va_b & excl_blocks), "val leaks mandatory exclusions"
    assert not (tr_b & va_b), "train and val share molecule/inchikey14"
    assert not (tr_f & va_f), "train and val share formulas"

    for grp in ("group_a", "group_a_cho", "group_b", "group_c", "group_d_np", "group_d_gnps"):
        sub = gm[gm["group"] == grp]
        gb = set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14))
        assert not (gb & tr_b), f"{grp} leaks into train by key/inchikey14"
        assert not (gb & va_b), f"{grp} leaks into val by key/inchikey14"
        if grp in ("group_a", "group_a_cho"):
            gf = set(sub["glacier_formula"].dropna())
            assert not (gf & tr_f), f"{grp} leaks into train by formula"
            assert not (gf & va_f), f"{grp} leaks into val by formula"
            assert not sub["in_massspecgym"].any(), f"{grp} contains MassSpecGym molecule"

    # Check Group A-CHO size strictly within 200..250
    n_acho = int((gm["group"] == "group_a_cho").sum())
    assert 200 <= n_acho <= 250, f"Group A-CHO size {n_acho} outside [200, 250]"

    # Verify 100% parity sample coverage in BOTH baseline and candidate manifests & zero shortlist self-inclusion
    manifest = pd.read_parquet(SC.GATE_DIR / "sim_manifest.parquet")
    parity = pd.read_parquet(SC.GATE_DIR / "parity_sample.parquet")
    base_set = set(zip(manifest.loc[manifest["need_baseline"], "glacier_smiles"], manifest.loc[manifest["need_baseline"], "energy"], manifest.loc[manifest["need_baseline"], "instrument"]))
    cand_set = set(zip(manifest.loc[manifest["need_candidate"], "glacier_smiles"], manifest.loc[manifest["need_candidate"], "energy"], manifest.loc[manifest["need_candidate"], "instrument"]))
    for _, pr in parity.iterrows():
        assert (str(pr["glacier_smiles"]), float(pr["energy"]), str(pr["instrument_baseline"])) in base_set
        assert (str(pr["glacier_smiles"]), float(pr["energy"]), str(pr["instrument_candidate"])) in cand_set

    sl = pd.read_parquet(SC.GATE_DIR / "rivals_shortlist.parquet")
    ans_map = gm.set_index("gate_mol_id")[["molecule_key", "inchikey14", "glacier_smiles"]].to_dict("index")
    for gmid, rk, rik, rgs in zip(sl["gate_mol_id"], sl["rival_key"], sl["rival_inchikey14"], sl["rival_glacier_smiles"]):
        a = ans_map[gmid]
        assert rk != a["molecule_key"] and rk != a["inchikey14"]
        if rik:
            assert rik != a["molecule_key"] and rik != a["inchikey14"]
        if rgs:
            assert rgs != a["glacier_smiles"]


# ------------------------------------------------------------------------------------------------ Stage 2 & sharding tests


def test_stage2_depth3_enumerator_matches_glacier_dag_exactly():
    """Verify Numba depth-<=3 exact breakpoint enumerator matches brute-force _dag.unique_rows bit-for-bit with zero duplicates."""
    import itertools
    from rdkit import Chem
    import stage2_label as S2L
    from pipeline.glacier._dag import unique_rows

    for raw in SAMPLE_SMILES:
        smi = Chem.MolToSmiles(Chem.MolFromSmiles(raw))
        mol = Chem.MolFromSmiles(smi)
        n, alo, ahi, am, ah, ao, bc, _ = S2L._mol_graph_arrays(smi)
        _, k_arr, _, _, _, _, _, clo, chi, ov = S2L.enumerate_depth3_fragments(n, alo, ahi, am, ah, ao, bc)
        assert not ov
        got = {(int(clo[i]), int(chi[i])) for i in range(len(k_arr))}
        assert len(got) == len(k_arr)

        adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)[None, :, :]
        pats = [np.zeros(n, dtype=bool)]
        for k in (1, 2, 3):
            for comb in itertools.combinations(range(n), k):
                m = np.zeros(n, dtype=bool)
                m[list(comb)] = True
                pats.append(m)
        rows = unique_rows(adj, np.stack(pats, axis=0)[None, :, :], np.array([n], dtype=np.int64))
        ref = set()
        for row in rows:
            w = row[1:]
            lo = int(w[0]) | ((int(w[1]) << 32) if len(w) > 1 else 0)
            hi = (int(w[2]) if len(w) > 2 else 0) | ((int(w[3]) << 32) if len(w) > 3 else 0)
            ref.add((lo, hi))
        assert got == ref


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_stage2_joint_gradients_teacher_anchor_and_resume_smoke(tmp_path):
    """Verify Stage 2 joint gradient flow (root_module + fragment_decoder + intensity head), exact 0 step-0 teacher
    distillation loss, end-to-end train + resume preserving teacher_path, and bit-identical 2-shard merge-shards."""
    import stage2_train as S2T
    import simulate_gpu as SG

    torch.set_num_threads(2)
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True)
    teacher = S2T.FrozenFragmentTeacher(net)
    smi = SAMPLE_SMILES[0]
    batch = T.prepare([T.features_of(smi)], [40.0], ["[M+H]+"], ["timsTOF"], net.inten_instruments)

    # Enable Stage 2 gradients BEFORE forward so autograd flows into BOTH fragment stage and intensity stage
    opt, params = S2T.make_stage2_optimizer(net, 1e-4, 2e-4, 1e-4, 2e-4, 1e-2, 1e-4)
    net.dropout_joint(False, False)
    prop = net.proposals_with_logits(batch)
    ref_fl, ref_fc = teacher(batch)
    assert torch.allclose(prop["frag_logits"], ref_fl, atol=1e-3, rtol=1e-5)
    assert torch.allclose(prop["frag_card_logits"], ref_fc, atol=1e-3, rtol=1e-5)

    nat = int(batch["num_atoms"][0].item())
    # Create 3 synthetic breakpoint targets: root (), 1-atom {0}, 2-atom {1, 2}
    masks = torch.zeros((3, nat), dtype=torch.float32)
    masks[1, 0] = 1.0
    masks[2, 1] = 1.0
    masks[2, 2] = 1.0
    tgts = [{"cards": torch.tensor([0, 1, 2], dtype=torch.long), "masks": masks, "weights": torch.tensor([1.0, 2.0, 2.0])}]

    floss0, parts0 = S2T.breakpoint_set_loss(
        prop["frag_logits"], prop["frag_card_logits"], batch["num_atoms"], tgts,
        ref_logits=ref_fl, ref_card_logits=ref_fc, distill_weight=0.25,
    )
    assert parts0["frag_distill"] < 1e-6, f"step-0 distill loss should be 0, got {parts0}"

    root_before = net.root_module.graph_node_feature.atom_encoder.weight.detach().clone()
    fdec_before = net.frag_card_mapper.weight.detach().clone()
    idec_before = net.token_mapper.weight.detach().clone()
    m, it, vp, _ = net.spectrum_rows(batch, prop=prop)
    tgt_bin = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((1, TR.MAX_PEAKS), dtype=torch.float32)
    tgt_bin[0, :2] = torch.from_numpy(np.floor(np.array([121.0284, 163.0390]) * TR.SCALE).astype(np.int64) + 1)
    tgt_w[0, :2] = 1.0 / np.sqrt(2.0)
    cut_bin = torch.tensor([int(np.floor(181.0 * TR.SCALE)) + 1], dtype=torch.long)
    loss = TR.spectrum_loss(m, it, vp, cut_bin, tgt_bin, tgt_w).mean() + 0.1 * floss0
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert not torch.equal(net.root_module.graph_node_feature.atom_encoder.weight, root_before)
    assert not torch.equal(net.frag_card_mapper.weight, fdec_before)
    assert not torch.equal(net.token_mapper.weight, idec_before)

    # End-to-end CLI smoke: Stage 2 train 2 steps + resume 2 steps + 2-shard merge-shards parity
    init_p = tmp_path / "init_arm3.pt"
    T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True).save(init_p)
    tdir = tmp_path / "table"
    tdir.mkdir()
    rows, lrows, mz_parts, it_parts, offs = [], [], [], [], [0]
    for i, s in enumerate(SAMPLE_SMILES):
        gs = G._chem.normalize_smiles(s)
        pmz = 181.05 + 10.0 * i
        mz = np.array([80.0 + i, 121.0284, 163.0390, pmz - 0.001], dtype=np.float64)
        it_a = np.array([0.2, 1.0, 0.5, 0.3], dtype=np.float32)
        mz_parts.append(mz)
        it_parts.append(it_a)
        offs.append(offs[-1] + len(mz))
        rows.append({
            "observation_key": f"obs_{i}", "ingest_lib": "enveda-180" if i % 2 == 0 else "mona",
            "molecule_key": f"KEY{i:011d}", "inchikey14": f"KEY{i:011d}", "glacier_smiles": gs,
            "glacier_formula": G._chem.form_from_smi(gs), "instrument_class": "timsTOF" if i % 2 == 0 else "Orbitrap",
            "energy": 40.0, "precursor_mz": pmz, "heavy_atoms": 13, "cho_only": SC.is_cho_only(gs),
            "is_glycoside": SC.is_glycoside(gs), "in_massspecgym": False, "n_peaks_full": len(mz),
            "n_peaks_frag": len(mz) - 1, "split": "val" if i == 3 else "train", "fold": -1 if i == 3 else i % 5,
        })
        lrows.append({"row_idx": i, "bp_cards": [0, 1], "bp_atoms": [0], "bp_weights": [50, 200]})
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), tdir / "spectra.parquet")
    np.save(tdir / "peaks_mz.npy", np.concatenate(mz_parts))
    np.save(tdir / "peaks_it.npy", np.concatenate(it_parts))
    np.save(tdir / "offsets.npy", np.array(offs, dtype=np.int64))
    lab_p = tmp_path / "labels.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(lrows), preserve_index=False), lab_p)

    s2_out = tmp_path / "s2_runs"
    r1 = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS / "stage2_train.py"),
            "--name", "s2smoke", "--table", str(tdir), "--labels", str(lab_p),
            "--out-root", str(s2_out), "--init", str(init_p),
            "--steps", "4", "--stop-step", "2", "--batch", "2", "--workers", "0", "--threads", "2",
            "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert r1.returncode == 0, r1.stderr[-2000:]
    r2 = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPTS / "stage2_train.py"),
            "--name", "s2smoke", "--table", str(tdir), "--labels", str(lab_p),
            "--out-root", str(s2_out), "--init", str(init_p), "--resume", str(s2_out / "s2smoke"),
            "--steps", "4", "--batch", "2", "--workers", "0", "--threads", "2",
            "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu",
        ],
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, r2.stderr[-2000:]
    st = torch.load(s2_out / "s2smoke" / "train_state.pt", map_location="cpu", weights_only=False)
    assert st["step"] == 4 and st["teacher_path"] == str(init_p)

    # Verify 2-shard Gate simulation + merge-shards matches unsharded bit-identically
    gdir = tmp_path / "gate2"
    gdir.mkdir()
    g_smis = [G._chem.normalize_smiles(s) for s in SAMPLE_SMILES[:3]]
    mols = pd.DataFrame([
        {
            "gate_mol_id": f"group_a:m{k}", "group": "group_a", "source_dataset": "enveda-180",
            "source_molecule_id": f"m{k}", "molecule_key": f"MKEY{k:010d}", "inchikey14": f"MKEY{k:010d}",
            "answer_smiles": g_smis[k], "glacier_smiles": g_smis[k], "glacier_formula": G._chem.form_from_smi(g_smis[k]),
            "answer_formula_key": -1, "in_massspecgym": False, "cho_only": SC.is_cho_only(g_smis[k]),
            "is_glycoside": False, "fold": "holdout", "nearest_train_tanimoto": 0.35,
        }
        for k in range(2)
    ])
    mh = pd.DataFrame([
        {
            "gate_mol_id": f"group_a:m{k}", "group": "group_a", "spectrum_id": f"s{k}", "adduct": "[M+H]+",
            "instrument_class": "timsTOF", "energies": [40.0], "is_merged": False, "precursor_mz": 181.05 + 10 * k,
            "ms2_mzs": [121.0284, 163.0390], "ms2_normalized_intensities": [1.0, 0.5],
        }
        for k in range(2)
    ])
    proxy = pd.DataFrame(columns=mh.columns)
    rivals = pd.DataFrame([
        {
            "gate_mol_id": f"group_a:m{k}", "group": "group_a", "rival_set": "hard", "rival_rank": 1,
            "rival_key": f"RKEY{k:010d}", "rival_inchikey14": f"RKEY{k:010d}",
            "rival_smiles": g_smis[2], "rival_glacier_smiles": g_smis[2], "tanimoto": 0.4,
        }
        for k in range(2)
    ])
    sl = pd.DataFrame(columns=["gate_mol_id", "group", "rival_set", "rival_rank", "rival_key", "rival_smiles", "rival_glacier_smiles", "tanimoto", "capture_score", "capture_raw_glacier"])
    man_rows = []
    for s in g_smis:
        for e in (35.0, 40.0):
            man_rows.append({"glacier_smiles": s, "energy": e, "instrument": "timsTOF", "heavy_atoms": 13, "need_baseline": False, "need_candidate": True})
    manifest = pd.DataFrame(man_rows)
    parity = pd.DataFrame([
        {"gate_mol_id": f"group_a:m{k}", "group": "group_a", "glacier_smiles": g_smis[k], "energy": 40.0, "instrument_baseline": "QTOF", "instrument_candidate": "timsTOF"}
        for k in range(2)
    ])
    for name, df_w in (("molecules.parquet", mols), ("spectra_mh.parquet", mh), ("spectra_proxy.parquet", proxy),
                       ("rivals_index.parquet", rivals), ("rivals_shortlist.parquet", sl), ("sim_manifest.parquet", manifest),
                       ("parity_sample.parquet", parity)):
        pq.write_table(pa.Table.from_pandas(df_w, preserve_index=False), gdir / name)

    unsharded = tmp_path / "ev_all"
    sh0 = tmp_path / "ev_sh0"
    sh1 = tmp_path / "ev_sh1"
    merged_dir = tmp_path / "ev_merged"
    ckpt = s2_out / "s2smoke" / "last.pt"
    for cmd in (
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "simulate", "--ckpt", str(ckpt), "--mode", "candidate", "--gate", str(gdir), "--out", str(unsharded), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2"],
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "simulate", "--ckpt", str(ckpt), "--mode", "candidate", "--gate", str(gdir), "--out", str(sh0), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2", "--shard-id", "0", "--num-shards", "2"],
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "simulate", "--ckpt", str(ckpt), "--mode", "candidate", "--gate", str(gdir), "--out", str(sh1), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2", "--shard-id", "1", "--num-shards", "2"],
        [sys.executable, "-I", str(SCRIPTS / "simulate_gpu.py"), "merge-shards", "--shards", str(sh0), str(sh1), "--out", str(merged_dir)],
    ):
        rr = subprocess.run(cmd, capture_output=True, text=True)
        assert rr.returncode == 0, rr.stderr[-2000:]

    u_mol = pd.read_parquet(unsharded / "scores_molecules.parquet").sort_values(["gate_mol_id", "eval_setting", "rival_set"]).reset_index(drop=True)
    m_mol = pd.read_parquet(merged_dir / "scores_molecules.parquet").sort_values(["gate_mol_id", "eval_setting", "rival_set"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(u_mol, m_mol)
    assert len(pd.read_parquet(merged_dir / "parity_gpu.parquet")) == 2
