"""Unit, chemistry, gradient-flow, backward-compatibility, and zero-leakage tests for native negative-mode GLACIER."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
NEG_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"
POS_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
for p in (NEG_SCRIPTS, POS_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import neg_common as NC  # noqa: E402
import pipeline.glacier as G  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier import timstof as T  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # C15H10O7, M = 302.042653
SALICYLIC = "O=C(O)c1ccccc1O"  # C7H6O3, M = 138.031694
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"  # C9H8O4, M = 180.042259
RUTIN_GLY = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"  # C6H12O6 glucose


def test_adduct_mapping_and_supported_adducts():
    """clean/adducts.py spellings map cleanly to _chem.py vocabulary across all 4 negative test adducts."""
    assert T.normalize_glacier_adduct("[M+CH2O2-H]-") == "[M+CHO2]-"
    assert T.normalize_glacier_adduct("[M+HCOO]-") == "[M+CHO2]-"
    assert T.normalize_glacier_adduct("[M+FA-H]-") == "[M+CHO2]-"
    assert T.normalize_glacier_adduct("[M-H]-") == "[M-H]-"
    assert T.normalize_glacier_adduct("[M+Cl]-") == "[M+Cl]-"
    assert T.normalize_glacier_adduct("[M-H2O-H]-") == "[M-H2O-H]-"
    assert T.normalize_glacier_adduct("[M-H-H2O]-") == "[M-H2O-H]-"
    assert T.normalize_glacier_adduct("[M+H]+") == "[M+H]+"
    assert T.normalize_glacier_adduct("[M+Na]+") == "[M+Na]+"
    for ad in ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"):
        assert ad in T.SUPPORTED_ADDUCTS
        ga = T.normalize_glacier_adduct(ad)
        assert ga in gchem.ion2onehot_pos and ga in gchem.ion2mass
        assert not gchem.is_positive_adduct(ga)
    with pytest.raises(ValueError):
        T.normalize_glacier_adduct("[M+Li]+")


def test_negative_adduct_embedding_and_unified_deprotonated_fragment_shifts():
    """All 4 negative adducts get distinct Graphormer adduct indices while sharing deprotonated [F-H]- / [F]-. shifts."""
    f = T.features_of(gchem.normalize_smiles(SALICYLIC))
    adducts = ["[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"]
    batch = T.prepare([f] * 4, [30.0] * 4, adducts, ["timsTOF"] * 4)

    expected_oh = [gchem.ion2onehot_pos[T.normalize_glacier_adduct(a)] for a in adducts]
    assert batch["adducts"].long().tolist() == expected_oh
    assert len(set(expected_oh)) == 4

    # Mode 0 is deprotonated (-H + e), mode 1 is radical (+e) for all 4 negative adducts
    deprot = gchem.ion2mass["[M-H]-"]
    rad = gchem.ELECTRON_MASS
    for i in range(4):
        assert float(batch["adduct_mass_shifts"][i, 0]) == pytest.approx(deprot, abs=1e-6)
        assert float(batch["adduct_mass_shifts"][i, 1]) == pytest.approx(rad, abs=1e-7)

    # Positive adducts remain untouched
    b_pos = T.prepare([f, f], [35.0, 35.0], ["[M+H]+", "[M+Na]+"], ["QTOF", "QTOF"])
    assert float(b_pos["adduct_mass_shifts"][0, 0]) == pytest.approx(gchem.ion2mass["[M+H]+"], abs=1e-6)
    assert float(b_pos["adduct_mass_shifts"][1, 0]) == pytest.approx(gchem.ion2mass["[M+Na]+"], abs=1e-6)
    assert float(b_pos["adduct_mass_shifts"][0, 1]) == pytest.approx(-gchem.ELECTRON_MASS, abs=1e-7)


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_exact_negative_natural_product_fragment_and_neutral_loss_masses():
    """Verify exact deprotonated fragment and -H2O/-2H2O/-CO2/-CO masses on quercetin and salicylic acid."""
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True)

    # 1. Quercetin: [M-H]- = 301.0354, [M-H-H2O]- = 283.0248, [M-H-CO]- = 273.0405, [M-H-CO2]- = 257.0455,
    #    RDA C7H3O4- = 151.0037, RDA C8H3O5- = 178.9986, C7H3O4- - CO2 = 107.0139
    q_smi = gchem.normalize_smiles(QUERCETIN)
    qf = T.features_of(q_smi)
    q_batch = T.prepare([qf], [35.0], ["[M-H]-"], ["timsTOF"])
    q_masses = net.valid_candidate_masses(q_batch, extra_losses=("H2O", "2H2O", "CO2", "CO"))[0]
    for target_mz, label in (
        (301.03538, "quercetin [M-H]-"),
        (283.02481, "quercetin [M-H-H2O]-"),
        (273.04046, "quercetin [M-H-CO]-"),
        (257.04555, "quercetin [M-H-CO2]-"),
        (151.00368, "quercetin RDA C7H3O4-"),
        (178.99860, "quercetin RDA C8H3O5-"),
        (107.01385, "quercetin C7H3O4- - CO2"),
    ):
        err = float(np.min(np.abs(q_masses - target_mz)))
        assert err < 1e-3, f"missing {label} ({target_mz:.5f} Da), nearest err={err:.5f} Da"

    # Also verify exact RDA fragment mask directly through _compute_masses_and_valid on salicylic acid
    s_smi = gchem.normalize_smiles(SALICYLIC)
    sf = T.features_of(s_smi)
    s_batch = T.prepare([sf], [30.0], ["[M-H]-"], ["timsTOF"])
    # Intact molecule fragment mask (all heavy atoms = True)
    n_at = int(s_batch["num_atoms"][0].item())
    intact_frag = torch.ones((1, n_at), dtype=torch.bool)
    counts = torch.tensor([1], dtype=torch.long)
    frag_form = s_batch["root_form_vecs"].unsqueeze(1)
    frag_mask = torch.zeros((1, 1), dtype=torch.bool)
    fm, vp = net._compute_masses_and_valid(
        intact_frag, counts, frag_form, frag_mask,
        s_batch["atom_hs"], s_batch["total_hs"],
        s_batch["adduct_mass_shifts"], s_batch["masses"],
        ("H2O", "2H2O", "CO2", "CO"),
    )
    # Center H-shift index k = max_broken_bonds = 6
    k = net.max_broken_bonds
    # shift 0: [M-H]- = 137.02442
    assert bool(vp[0, 0, 0, k].item())
    assert float(fm[0, 0, 0, k].item()) == pytest.approx(137.024418, abs=5e-4)
    # shift 2 (-H2O): [M-H-H2O]- = 119.01385
    assert bool(vp[0, 0, 2, k].item())
    assert float(fm[0, 0, 2, k].item()) == pytest.approx(119.013853, abs=5e-4)
    # shift 4 (-CO2): [M-H-CO2]- = 93.03459 (C6H5O-)
    assert bool(vp[0, 0, 4, k].item())
    assert float(fm[0, 0, 4, k].item()) == pytest.approx(93.034588, abs=5e-4)
    # shift 5 (-CO): [M-H-CO]- = 109.02950
    assert bool(vp[0, 0, 5, k].item())
    assert float(fm[0, 0, 5, k].item()) == pytest.approx(109.029503, abs=5e-4)

    # Check carbon/oxygen/hydrogen chemical validity guard: C6H6 (benzene) has 0 O -> all 4 losses invalid!
    bz = T.features_of(gchem.normalize_smiles("c1ccccc1"))
    b_bz = T.prepare([bz], [30.0], ["[M-H]-"], ["timsTOF"])
    n_bz = int(b_bz["num_atoms"][0].item())
    _, vp_bz = net._compute_masses_and_valid(
        torch.ones((1, n_bz), dtype=torch.bool),
        torch.tensor([1], dtype=torch.long),
        b_bz["root_form_vecs"].unsqueeze(1),
        torch.zeros((1, 1), dtype=torch.bool),
        b_bz["atom_hs"], b_bz["total_hs"],
        b_bz["adduct_mass_shifts"], b_bz["masses"],
        ("H2O", "2H2O", "CO2", "CO"),
    )
    assert not vp_bz[0, 0, 2:, :].any(), "benzene has no oxygen so -H2O/-2H2O/-CO2/-CO must all be invalid"


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_backward_compatibility_positive_checkpoints_and_negative_simulate_timstof(tmp_path):
    """[M+H]+ outputs remain bit-identical to archived CheckpointGLACIER; simulate_timstof runs all 4 negative adducts."""
    torch.set_num_threads(2)
    ref = G.load(G.CHECKPOINT, threads=2)
    pos_arm2 = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=False)
    neg_net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True)

    # 1. Exact bit-for-bit positive-mode backward compatibility
    for inst_ref, inst_new in (("QTOF", "timsTOF"), ("Orbitrap", "Orbitrap")):
        s_ref = G.simulate(ref, [ASPIRIN, QUERCETIN], 35.0, "[M+H]+", inst_ref, batch_size=2)
        s_a2 = T.simulate_timstof(pos_arm2, [ASPIRIN, QUERCETIN], 35.0, "[M+H]+", inst_new, batch_size=2)
        for a, b in zip(s_ref, s_a2):
            assert np.array_equal(a.mz, b.mz)
            assert np.array_equal(a.intensity, b.intensity)

    # 2. Save/load roundtrip for 4-loss negative checkpoint + simulate_timstof on all 4 negative adducts
    ckpt_p = tmp_path / "neg_test.pt"
    neg_net.save(ckpt_p, {"polarity": "negative"})
    assert T.is_timstof_checkpoint(ckpt_p)
    loaded = T.load_checkpoint(ckpt_p, threads=2)
    assert loaded.losses == ("H2O", "2H2O", "CO2", "CO")
    assert loaded.own_encoder is True
    for ad in ("[M-H]-", "[M+CH2O2-H]-", "[M+HCOO]-", "[M+FA-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M-H-H2O]-"):
        sims = T.simulate_timstof(loaded, [SALICYLIC, QUERCETIN], [30.0, 40.0], adduct=ad, instrument="timsTOF", batch_size=2)
        assert all(s is not None and len(s.mz) > 0 for s in sims)
        assert all(float(s.mz.max()) < 400.0 for s in sims)

    # 3. Direct negative-mode stoichiometry & bare-electron guards in _compute_masses_and_valid()
    # Positive mode with open loss gate remains bit-for-bit invariant (extra_h == 0)
    pos_open = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=False)
    pos_open.output_ext_gate.data.fill_(1.0)
    f_ox = T.features_of(gchem.normalize_smiles("O=C(O)C(=O)O"))  # oxalic acid (C2H2O4): has 0-H fragments and H=2 -H2O boundary
    b_pos = T.prepare([f_ox], [35.0], ["[M+H]+"], ["timsTOF"])
    b_neg = T.prepare([f_ox], [35.0], ["[M-H]-"], ["timsTOF"])
    with torch.no_grad():
        m_neg, it_neg, vp_neg, _ = pos_open.spectrum_rows(b_neg)
        m_pos, _, vp_pos, _ = pos_open.spectrum_rows(b_pos)
    # No bare-electron / < 1.0 Da ghost masses marked valid in negative mode
    assert (m_neg[vp_neg] >= 1.0).all().item(), f"found <1 Da valid negative mass: {m_neg[vp_neg].min().item()}"
    # Positive mode keeps non-empty valid loss channels with open gate
    assert vp_pos.any().item() and vp_neg.any().item()


@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_negative_adduct_column_gradients_stage1_and_stage2():
    """Verify gradients flow into negative adduct columns of inten_root_module (Stage 1) and root_module (Stage 2)."""
    import train as S1

    torch.set_num_threads(2)
    net = T.TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O", "CO2", "CO"), own_encoder=True)
    nf = net.node_feats
    neg_cols = [nf + gchem.ion2onehot_pos[a] for a in ("[M-H]-", "[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-")]

    f = T.features_of(gchem.normalize_smiles(QUERCETIN))
    batch = T.prepare([f] * 4, [35.0] * 4, ["[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"], ["timsTOF"] * 4)
    # Pick a valid -CO2 mass exclusive to CO2 loss (not shadowed by an already-positive base fragment bin)
    base_m = net.valid_candidate_masses(batch, extra_losses=())[0]
    co2_m = net.valid_candidate_masses(batch, extra_losses=("CO2",))[0]
    excl_co2 = [m for m in co2_m if len(base_m) == 0 or np.min(np.abs(base_m - m)) > 0.05]
    assert len(excl_co2) > 0, "expected unique -CO2 candidate masses for quercetin"
    tgt_bin = torch.zeros((4, S1.MAX_PEAKS), dtype=torch.long)
    tgt_w = torch.zeros((4, S1.MAX_PEAKS), dtype=torch.float32)
    mzs = np.sort(np.array([301.0354, *excl_co2[:3]], dtype=np.float64))
    for i in range(4):
        tgt_bin[i, : len(mzs)] = torch.from_numpy(np.floor(mzs * S1.SCALE).astype(np.int64) + 1)
        tgt_w[i, : len(mzs)] = 1.0 / np.sqrt(len(mzs))
    cut_bin = torch.full((4,), int(np.floor(301.10 * S1.SCALE)) + 1, dtype=torch.long)

    # Stage 1: inten_root_module negative adduct columns & CO2 gate receive gradients; root_module stays frozen
    root_before = net.root_module.graph_node_feature.atom_encoder.weight.detach().clone()
    inten_before = net.inten_root_module.graph_node_feature.atom_encoder.weight.detach().clone()
    opt, _ = S1.make_optimizer(net, lr=2e-4, encoder_lr=2e-4, gate_lr=5e-2, weight_decay=1e-4)
    net.dropout(False)
    m, it, vp, _ = net.spectrum_rows(batch)
    S1.spectrum_loss(m, it, vp, cut_bin, tgt_bin, tgt_w).mean().backward()
    opt.step()
    assert torch.equal(net.root_module.graph_node_feature.atom_encoder.weight, root_before)
    diff_inten = (net.inten_root_module.graph_node_feature.atom_encoder.weight - inten_before).detach().abs()
    for col in neg_cols:
        assert diff_inten[:, col].max().item() > 0.0, f"inten_root_module adduct col {col} got zero grad"
    assert net.output_ext_gate[2].detach().item() > 0.0, "CO2 loss gate did not open on 93.0346 target"

    # Stage 2: unfreezing root_module lets negative adduct columns in root_module train cleanly
    groups = net.trainable_joint(frag_encoder=True, inten_encoder=True)
    all_p = [p for plist in groups.values() for p in plist]
    opt2 = torch.optim.AdamW(all_p, lr=2e-4)
    net.dropout_joint(False, False)
    prop = net.proposals_with_logits(batch)
    # Dummy breakpoint loss directly on frag_logits to verify root_module adduct column grads
    loss2 = (prop["frag_logits"][-1] ** 2).mean()
    opt2.zero_grad(set_to_none=True)
    loss2.backward()
    opt2.step()
    diff_root = (net.root_module.graph_node_feature.atom_encoder.weight - root_before).detach().abs()
    for col in neg_cols:
        assert diff_root[:, col].max().item() > 0.0, f"root_module adduct col {col} got zero grad in Stage 2"


def test_neg_term_peaks_parity_with_simulated_py_and_formate_cl_cut():
    """neg_common.neg_term_peaks matches simulated.py exactly across all 4 negative adducts, and formate/Cl full cut strips adduct."""
    rng = np.random.default_rng(42)
    for adduct in NC.NEG_ADDUCTS:
        mz = np.sort(rng.uniform(50.0, 400.0, 80))
        it = rng.uniform(0.001, 1.0, 80)
        pmz = 350.0
        ref = SIM.peaks_of(mz, it, pmz, adduct)
        mine = NC.neg_term_peaks(mz, it, pmz, adduct)
        assert (ref is None) == (mine is None)
        if ref is not None:
            assert mine[0] == pytest.approx(ref[0], abs=1e-9)
            assert np.allclose(mine[1], ref[1])
            assert np.allclose(mine[2], ref[2])

    # Formate [M+CH2O2-H]- at precursor 347.0408 has [M-H]- at 301.0354 -> full cut ~ 301.0854
    assert NC.neg_full_cut(347.0408, "[M+CH2O2-H]-") == pytest.approx(347.0408 - NC.HCOOH + 0.05, abs=1e-6)
    # Chloride [M+Cl]- at precursor 337.0120 has [M-H]- at 301.0354 -> full cut ~ 301.0854
    assert NC.neg_full_cut(337.0120, "[M+Cl]-") == pytest.approx(337.0120 - NC.CL - NC.PROTON + 0.05, abs=1e-6)
    # [M-H]- at precursor 301.0354 -> full cut ~ 301.0854
    assert NC.neg_full_cut(301.0354, "[M-H]-") == pytest.approx(301.0854, abs=1e-6)


@pytest.mark.slow
@pytest.mark.skipif(not G.CHECKPOINT.exists(), reason="GLACIER release checkpoint is not installed")
def test_neg_cpu_end_to_end_smoke_label_train_s2_and_gate(tmp_path):
    """Fast CPU smoke test: negative depth-<=3 labeller -> Stage 1 train/resume -> Stage 2 train -> Negative Gate eval."""
    import subprocess
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stage2_neg_label as S2NL

    # 1. Verify negative-mode Numba depth-<=3 matcher hits exact salicylic [M-H-CO2]- = 93.0346 and [M-H]- = 137.0244
    s_smi = gchem.normalize_smiles(SALICYLIC)
    n, alo, ahi, am, ac, ah, ao, bc, tot_h = S2NL._mol_graph_arrays_neg(s_smi)
    bp, k_arr, mass, fc, fh, fo, _, bpen, _, _, ov = S2NL.enumerate_depth3_fragments_neg(n, alo, ahi, am, ac, ah, ao, bc)
    assert not ov and len(k_arr) > 0
    b_idx, b_kind, b_err = S2NL.match_peaks_to_fragments_neg(
        np.array([93.03459, 137.02442], dtype=np.float64), mass, fc, fh, fo, k_arr, bpen, tot_h, True, 0.01, 15.0
    )
    assert (b_idx >= 0).all() and (b_err < 1e-3).all()

    # 2. Build tiny synthetic negative training table covering all 4 negative adducts
    tdir = tmp_path / "table"
    tdir.mkdir()
    sample = [
        (SALICYLIC, "[M-H]-", 137.0244, [93.0346, 137.0244]),
        (QUERCETIN, "[M+CH2O2-H]-", 347.0408, [151.0037, 178.9986, 273.0405, 301.0354]),
        (ASPIRIN, "[M+Cl]-", 215.0117, [137.0244, 179.0350]),
        (RUTIN_GLY, "[M-H2O-H]-", 161.0455, [89.0244, 119.0350, 161.0455]),
    ]
    rows, mz_parts, it_parts, offs = [], [], [], [0]
    for i, (raw_s, ad, pmz, pk_list) in enumerate(sample):
        gs = gchem.normalize_smiles(raw_s)
        mz = np.array(pk_list, dtype=np.float64)
        it = np.linspace(0.5, 1.0, len(mz)).astype(np.float32)
        mz_parts.append(mz)
        it_parts.append(it)
        offs.append(offs[-1] + len(mz))
        rows.append({
            "observation_key": f"nobs_{i}",
            "ingest_lib": "enveda-180" if i % 2 == 0 else "mona",
            "molecule_key": f"NKEY{i:010d}",
            "inchikey14": f"NKEY{i:010d}",
            "glacier_smiles": gs,
            "glacier_formula": gchem.form_from_smi(gs),
            "adduct": ad,
            "instrument_class": "timsTOF" if i % 2 == 0 else "Orbitrap",
            "energy": 35.0,
            "precursor_mz": pmz,
            "heavy_atoms": int(len(gchem.AtomTable(gs).atom_symbols)),
            "cho_only": NC.is_cho_only(gs),
            "is_glycoside": NC.is_glycoside(gs),
            "in_massspecgym": False,
            "n_peaks_full": len(mz),
            "n_peaks_frag": max(1, len(mz) - 1),
            "split": "val" if i == 3 else "train",
            "fold": -1 if i == 3 else i % 5,
        })
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), tdir / "spectra.parquet")
    np.save(tdir / "peaks_mz.npy", np.concatenate(mz_parts))
    np.save(tdir / "peaks_it.npy", np.concatenate(it_parts))
    np.save(tdir / "offsets.npy", np.array(offs, dtype=np.int64))

    # 3. Label + Stage 1 (2 steps) + Stage 2 (2 steps)
    lab_dir = tmp_path / "labels"
    s1_dir = tmp_path / "s1"
    s2_dir = tmp_path / "s2"
    for cmd in (
        [sys.executable, "-I", str(NEG_SCRIPTS / "stage2_neg_label.py"), "--table", str(tdir), "--out", str(lab_dir), "--processes", "1"],
        [sys.executable, "-I", str(NEG_SCRIPTS / "train_neg.py"), "--name", "s1smoke", "--table", str(tdir), "--out-root", str(s1_dir),
         "--release-ckpt", str(G.CHECKPOINT), "--steps", "2", "--batch", "2", "--workers", "0", "--threads", "2", "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu"],
        [sys.executable, "-I", str(NEG_SCRIPTS / "stage2_neg_train.py"), "--name", "s2smoke", "--table", str(tdir), "--labels", str(lab_dir / "labels.parquet"),
         "--out-root", str(s2_dir), "--init", str(s1_dir / "s1smoke" / "best.pt"), "--steps", "2", "--batch", "2", "--workers", "0", "--threads", "2", "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu"],
    ):
        rr = subprocess.run(cmd, capture_output=True, text=True)
        assert rr.returncode == 0, f"{cmd[2]} failed:\n{rr.stderr[-2500:]}"

    assert (s2_dir / "s2smoke" / "best.pt").exists()
    ckpt = s2_dir / "s2smoke" / "best.pt"

    # 4. Tiny Negative Gate simulation (base_shift, base_neg, candidate) + parity_cpu + evaluate_neg_gate
    gdir = tmp_path / "gate"
    gdir.mkdir()
    q_gs = gchem.normalize_smiles(QUERCETIN)
    s_gs = gchem.normalize_smiles(SALICYLIC)
    mols = pd.DataFrame([{
        "gate_mol_id": "neg_enveda:m0", "group": "neg_enveda", "source_dataset": "enveda_natural_products",
        "source_molecule_id": "m0", "molecule_key": "QKEY0000000000", "inchikey14": "QKEY0000000000",
        "answer_smiles": q_gs, "glacier_smiles": q_gs, "glacier_formula": gchem.form_from_smi(q_gs),
        "answer_formula_key": -1, "in_massspecgym": False, "cho_only": True, "is_glycoside": False,
        "fold": "0", "nearest_train_tanimoto": 0.35,
    }])
    sp_neg = pd.DataFrame([{
        "gate_mol_id": "neg_enveda:m0", "group": "neg_enveda", "spectrum_id": "sp0", "adduct": "[M+CH2O2-H]-",
        "instrument_class": "timsTOF", "energies": [35.0], "is_merged": False, "precursor_mz": 347.0408,
        "ms2_mzs": [151.0037, 178.9986, 273.0405, 301.0354], "ms2_normalized_intensities": [1.0, 0.8, 0.4, 0.5],
    }])
    rivals = pd.DataFrame([{
        "gate_mol_id": "neg_enveda:m0", "group": "neg_enveda", "rival_set": "hard", "rival_rank": 1,
        "rival_key": "SKEY0000000001", "rival_inchikey14": "SKEY0000000001",
        "rival_smiles": s_gs, "rival_glacier_smiles": s_gs, "tanimoto": 0.4,
    }])
    sl = pd.DataFrame(columns=["gate_mol_id", "group", "rival_set", "rival_rank", "rival_key", "rival_inchikey14", "rival_smiles", "rival_glacier_smiles", "tanimoto", "capture_score"])
    manifest = pd.DataFrame([
        {"glacier_smiles": q_gs, "adduct": "[M+H]+", "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 22, "need_base_shift": True, "need_base_neg": False, "need_candidate": False},
        {"glacier_smiles": s_gs, "adduct": "[M+H]+", "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 10, "need_base_shift": True, "need_base_neg": False, "need_candidate": False},
        {"glacier_smiles": q_gs, "adduct": "[M-H]-", "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 22, "need_base_shift": False, "need_base_neg": True, "need_candidate": False},
        {"glacier_smiles": s_gs, "adduct": "[M-H]-", "energy": 35.0, "instrument": "QTOF", "heavy_atoms": 10, "need_base_shift": False, "need_base_neg": True, "need_candidate": False},
        {"glacier_smiles": q_gs, "adduct": "[M+CH2O2-H]-", "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 22, "need_base_shift": False, "need_base_neg": False, "need_candidate": True},
        {"glacier_smiles": s_gs, "adduct": "[M+CH2O2-H]-", "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 10, "need_base_shift": False, "need_base_neg": False, "need_candidate": True},
        {"glacier_smiles": q_gs, "adduct": "[M-H]-", "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 22, "need_base_shift": False, "need_base_neg": False, "need_candidate": True},
        {"glacier_smiles": s_gs, "adduct": "[M-H]-", "energy": 35.0, "instrument": "timsTOF", "heavy_atoms": 10, "need_base_shift": False, "need_base_neg": False, "need_candidate": True},
    ])
    parity = pd.DataFrame([{
        "gate_mol_id": "neg_enveda:m0", "group": "neg_enveda", "glacier_smiles": q_gs,
        "adduct_candidate": "[M+CH2O2-H]-", "energy": 35.0, "instrument_baseline": "QTOF", "instrument_candidate": "timsTOF",
    }])
    for name, df_w in (("molecules.parquet", mols), ("spectra_neg.parquet", sp_neg), ("rivals_index.parquet", rivals),
                       ("rivals_shortlist.parquet", sl), ("sim_manifest.parquet", manifest), ("parity_sample.parquet", parity)):
        pq.write_table(pa.Table.from_pandas(df_w, preserve_index=False), gdir / name)

    out_sh = tmp_path / "ev_shift"
    out_cn = tmp_path / "ev_cand"
    for cmd in (
        [sys.executable, "-I", str(NEG_SCRIPTS / "simulate_neg_gpu.py"), "simulate", "--ckpt", str(G.CHECKPOINT), "--mode", "base_shift",
         "--gate", str(gdir), "--out", str(out_sh), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2", "--gpu-procs", "1"],
        [sys.executable, "-I", str(NEG_SCRIPTS / "simulate_neg_gpu.py"), "simulate", "--ckpt", str(ckpt), "--mode", "candidate",
         "--gate", str(gdir), "--out", str(out_cn), "--device", "cpu", "--batch", "4", "--workers", "0", "--score-workers", "1", "--threads", "2", "--gpu-procs", "1"],
        [sys.executable, "-I", str(NEG_SCRIPTS / "simulate_neg_gpu.py"), "parity_cpu", "--ckpt", str(ckpt), "--run-dir", str(out_cn), "--threads", "2"],
        [sys.executable, "-I", str(NEG_SCRIPTS / "evaluate_neg_gate.py"), "--gate", str(gdir), "--baseline", str(out_sh), "--candidate", str(out_cn),
         "--out-md", str(tmp_path / "neg_gate.md"), "--out-json", str(tmp_path / "neg_gate.json")],
    ):
        rr = subprocess.run(cmd, capture_output=True, text=True)
        assert rr.returncode == 0, f"{cmd[2]} failed:\n{rr.stderr[-2500:]}"

    assert (tmp_path / "neg_gate.md").exists() and (out_cn / "parity_cpu.json").exists()


@pytest.mark.skipif(
    not (NC.TABLE_DIR / "spectra.parquet").exists() or not (NC.GATE_DIR / "molecules.parquet").exists(),
    reason="Negative table and gate have not been built in this worktree yet",
)
def test_neg_built_table_and_gate_zero_leakage():
    """Verify zero molecule_key, inchikey14, and formula leakage across train, val, Negative Gate, and mandatory exclusions."""
    import build_table as POS_BT

    excl_blocks, _ = POS_BT.load_all_exclusions()
    tv = pd.read_parquet(
        NC.TABLE_DIR / "spectra.parquet",
        columns=["split", "fold", "adduct", "molecule_key", "inchikey14", "glacier_formula", "heavy_atoms", "instrument_class"],
    )
    gm = pd.read_parquet(NC.GATE_DIR / "molecules.parquet")

    assert (tv["heavy_atoms"] <= 100).all()
    assert set(tv["adduct"].unique()) <= NC.NEG_ADDUCT_SET
    assert set(tv["instrument_class"].unique()) <= {"Orbitrap", "QTOF", "timsTOF"}

    tr = tv[tv["split"] == "train"]
    va = tv[tv["split"] == "val"]
    tr_b = set(tr["molecule_key"].str.slice(0, 14)) | set(tr["inchikey14"].str.slice(0, 14))
    va_b = set(va["molecule_key"].str.slice(0, 14)) | set(va["inchikey14"].str.slice(0, 14))
    tr_f = set(tr["glacier_formula"])
    va_f = set(va["glacier_formula"])

    assert not (tr_b & excl_blocks), "train leaks mandatory exclusions"
    assert not (va_b & excl_blocks), "val leaks mandatory exclusions"
    assert not (tr_b & va_b), "train and val share molecule_key/inchikey14"
    assert not (tr_f & va_f), "train and val share formulas"

    for grp in ("neg_group_a", "neg_group_a_cho", "neg_enveda", "neg_public_np"):
        sub = gm[gm["group"] == grp]
        assert len(sub) > 0, f"missing gate group {grp}"
        gb = set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14))
        assert not (gb & tr_b), f"{grp} leaks into train by molecule_key/inchikey14"
        assert not (gb & va_b), f"{grp} leaks into val by molecule_key/inchikey14"
        if grp in ("neg_group_a", "neg_group_a_cho"):
            gf = set(sub["glacier_formula"].dropna())
            assert not (gf & tr_f), f"{grp} leaks into train by formula"
            assert not (gf & va_f), f"{grp} leaks into val by formula"
            assert not sub["in_massspecgym"].any(), f"{grp} contains MassSpecGym molecule"
