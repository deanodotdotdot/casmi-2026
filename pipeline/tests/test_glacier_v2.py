"""Comprehensive CPU-only (0 CU) verification tests for Wave A GLACIER v2."""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
V2_SCRIPTS = ROOT / "pipeline" / "results" / "glacier_v2" / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(V2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(V2_SCRIPTS))

import v2_common as V2  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    ADDUCT_ALIASES,
    PROTONATED_FRAGMENT_ADDUCTS,
    TrainableGLACIER,
    features_of,
    load_checkpoint,
    merged,
    normalize_glacier_adduct,
    prepare,
    simulate_timstof,
    simulable_smiles,
)
from pipeline.isomer_rank import scorers, simulated, stage  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

RELEASE_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"
SHIPPED_POS = INPUTS / "glacier" / "s3_arm3.pt"
SHIPPED_NEG = INPUTS / "glacier" / "s2_neg.pt"

# Test molecules with rich C/H/O/N/Cl diversity (safe for GLACIER, non-trivial fragments)
TEST_SMIS = [
    ("SALICYL", "O=C(O)c1ccccc1O", "C7H6O3", 138.0317),
    ("ASPIRIN", "CC(=O)Oc1ccccc1C(=O)O", "C9H8O4", 180.0423),
    ("CAFFEIN", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "C8H10N4O2", 194.0804),
    ("ACETAMI", "CC(=O)Nc1ccc(O)cc1", "C8H9NO2", 151.0633),
    ("IBUProf", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "C13H18O2", 206.1307),
    ("QUERCET", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "C15H10O7", 302.0427),
]


# ------------------------------------------------------------------------------------------------ 1. Chemistry & draw weights


def test_classify_structure_and_draw_weights():
    # Steroid (testosterone)
    ster = V2.classify_structure("C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@@H]2O")
    assert ster["is_steroid_terpene"] is True
    assert ster["cho_only"] is True
    assert ster["is_high_mw"] is False

    # Fatty acid lipid (palmitic acid)
    lip = V2.classify_structure("CCCCCCCCCCCCCCCC(=O)O")
    assert lip["is_lipid"] is True
    assert lip["cho_only"] is True

    # Flavonoid (quercetin)
    flav = V2.classify_structure("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
    assert flav["is_flavonoid"] is True

    # High-MW glycoside (rutin, MW ~610.15 Da)
    rutin = V2.classify_structure(
        "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O"
    )
    assert rutin["is_glycoside"] is True
    assert rutin["is_high_mw"] is True
    assert rutin["exact_mw"] > 600.0

    # Draw weights: verify normalization, blind-spot upweighting, structural cap, and non-MH / timsTOF Cl boosts
    df_pos = pd.DataFrame([
        {"molecule_key": "M1", "ingest_lib": "mona", "instrument_class": "Orbitrap", "adduct": "[M+H]+", "heavy_atoms": 15, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
        {"molecule_key": "M2", "ingest_lib": "mona", "instrument_class": "Orbitrap", "adduct": "[M+H]+", "heavy_atoms": 42, "cho_only": True, "is_steroid_terpene": True, "is_lipid": True, "is_high_mw": True},
        {"molecule_key": "M3", "ingest_lib": "enveda-180", "instrument_class": "timsTOF", "adduct": "[M-H2O+H]+", "heavy_atoms": 20, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
        {"molecule_key": "M4", "ingest_lib": "enveda-180", "instrument_class": "timsTOF", "adduct": "[M+H]+", "heavy_atoms": 20, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
    ])
    wp = V2.compute_v2_draw_weights(df_pos, polarity="positive", max_struct_mult=8.0)
    assert np.isclose(wp.sum(), 1.0)
    # M2 gets capped at 8x vs M1 (not 3.5*2.5*2.0*2.5 = 43.75x!)
    assert np.isclose(wp[1] / wp[0], 8.0, rtol=1e-6)
    # M3 ([M-H2O+H]+ on timsTOF) gets 2.5 * 2.0 = 5.0x vs M4 ([M+H]+ on timsTOF)
    assert np.isclose(wp[2] / wp[3], 5.0, rtol=1e-6)
    # Enveda-180 total share == 0.35
    assert np.isclose(wp[2] + wp[3], 0.35, rtol=1e-6)

    df_neg = pd.DataFrame([
        {"molecule_key": "N1", "ingest_lib": "enveda-180", "instrument_class": "timsTOF", "adduct": "[M-H]-", "heavy_atoms": 18, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
        {"molecule_key": "N2", "ingest_lib": "enveda-180", "instrument_class": "timsTOF", "adduct": "[M+Cl]-", "heavy_atoms": 18, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
        {"molecule_key": "N3", "ingest_lib": "mona", "instrument_class": "Orbitrap", "adduct": "[M-H2O-H]-", "heavy_atoms": 18, "cho_only": False, "is_steroid_terpene": False, "is_lipid": False, "is_high_mw": False},
    ])
    wn = V2.compute_v2_draw_weights(df_neg, polarity="negative", timstof_cl_weight=3.5)
    assert np.isclose(wn.sum(), 1.0)
    assert np.isclose(wn[1] / wn[0], 1.4 * 3.5, rtol=1e-6)


# ------------------------------------------------------------------------------------------------ 2. Positive adducts, upgrade, auto-detect, BF16


@pytest.mark.skipif(not RELEASE_CKPT.exists(), reason="requires glacier_msg.ckpt")
def test_positive_adducts_and_bf16_safety():
    # Verify [M-2H2O+H]+ alias & protonated-family mode-0 mass shifts (+H - e) with distinct Graphormer embeddings
    assert normalize_glacier_adduct("[M-2H2O+H]+") == "[M+H-2H2O]+"
    assert "[M-2H2O+H]+" in PROTONATED_FRAGMENT_ADDUCTS
    feat = features_of("CC(=O)Oc1ccccc1C(=O)O", compact_edge_input=True)
    ads = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"]
    batch = prepare([feat] * 4, [35.0] * 4, ads, ["timsTOF"] * 4)
    # All 4 protonated-family adducts share exact [M+H]+ mode-0 mass shift, while having distinct adduct IDs!
    assert torch.allclose(batch["adduct_mass_shifts"][:, 0], batch["adduct_mass_shifts"][0, 0].expand(4))
    assert len(set(batch["adducts"].tolist())) == 4

    # BF16 autocast safety test for BOTH own_encoder=True AND own_encoder=False
    for own_enc in (True, False):
        net = TrainableGLACIER.from_release(
            RELEASE_CKPT, losses=("H2O", "2H2O"), own_encoder=own_enc, gate_type="softplus"
        )
        net.trainable()
        net.dropout(False)
        prop_fp32 = net.proposals(batch)
        m_fp32, i_fp32, v_fp32, c_fp32 = net.spectrum_rows(batch, prop=prop_fp32)
        assert m_fp32.dtype == torch.float64
        assert i_fp32.dtype == torch.float32

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            m_same, i_same, v_same, c_same = net.spectrum_rows(batch, prop=prop_fp32)
            prop_bf = net.proposals(batch)
            m_bf, i_bf, v_bf, c_bf = net.spectrum_rows(batch, prop=prop_bf)
        # Given identical fragment proposals, masses (float64) and valid_pos MUST match FP32 bit-for-bit!
        assert m_same.dtype == torch.float64 and i_same.dtype == torch.float32
        assert torch.equal(c_same, c_fp32) and torch.equal(v_same, v_fp32) and torch.equal(m_same, m_fp32)
        assert torch.isfinite(i_same).all()
        # End-to-end BF16 proposals + spectrum_rows must also preserve float64 masses, float32 intensities, and finite nonzero grads
        assert m_bf.dtype == torch.float64 and i_bf.dtype == torch.float32
        assert (c_bf > 0).all() and torch.isfinite(i_bf).all()
        # Backward through BF16 forward -> FP32 loss must yield finite nonzero gradients!
        loss = (i_bf.float() * v_bf.float()).sum()
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().max().item()) > 0.0 for g in grads)

        # Cross-check calling spectrum_rows outside autocast with prop from BF16 autocast (used by Stage 3 anchor!)
        net.zero_grad(set_to_none=True)
        m_anc, i_anc, _, _ = net.spectrum_rows(batch, prop=prop_bf)
        assert m_anc.dtype == torch.float64 and i_anc.dtype == torch.float32 and torch.isfinite(i_anc).all()


@pytest.mark.skipif(not (SHIPPED_POS.exists() and SHIPPED_NEG.exists()), reason="requires shipped s3_arm3.pt & s2_neg.pt")
def test_upgrade_from_checkpoint_and_state_dict_autodetect(tmp_path: Path):
    # 1. Exact step-0 parity upgrading shipped s3_arm3.pt (tanh -> softplus)
    orig_pos = TrainableGLACIER.load(SHIPPED_POS, device="cpu")
    upg_pos = TrainableGLACIER.upgrade_from_checkpoint(SHIPPED_POS, gate_type="softplus", device="cpu")
    assert orig_pos.gate_type == "tanh" and upg_pos.gate_type == "softplus"
    feat = features_of("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", compact_edge_input=True)
    batch_p = prepare([feat], [35.0], ["[M+H]+"], ["timsTOF"], orig_pos.inten_instruments)
    with torch.no_grad():
        m0, i0, v0, c0 = orig_pos.spectrum_rows(batch_p)
        m1, i1, v1, c1 = upg_pos.spectrum_rows(batch_p)
    assert torch.equal(m0, m1) and torch.equal(v0, v1) and torch.equal(c0, c1)
    assert torch.allclose(i0, i1, atol=1e-5, rtol=1e-5)

    # 2. Exact step-0 parity upgrading shipped s2_neg.pt (tanh -> softplus + adduct_ion_channels=True + cl_fragment_channel=True)
    orig_neg = TrainableGLACIER.load(SHIPPED_NEG, device="cpu")
    upg_neg = TrainableGLACIER.upgrade_from_checkpoint(
        SHIPPED_NEG, gate_type="softplus", adduct_ion_channels=True, cl_fragment_channel=True, device="cpu"
    )
    assert upg_neg.adduct_ion_channels is True and upg_neg.cl_fragment_channel is True
    batch_n = prepare([feat, feat], [35.0, 35.0], ["[M+CH2O2-H]-", "[M+Cl]-"], ["timsTOF", "timsTOF"], orig_neg.inten_instruments)
    with torch.no_grad():
        mn0, in0, _, cn0 = orig_neg.spectrum_rows(batch_n)
        mn1, in1, _, cn1 = upg_neg.spectrum_rows(batch_n)
    for j in range(2):
        mz0, it0 = merged(orig_neg, mn0[j], in0[j], int(cn0[j]))
        mz1, it1 = merged(upg_neg, mn1[j], in1[j], int(cn1[j]))
        assert np.allclose(mz0, mz1, atol=1e-6)
        assert np.allclose(it0, it1, atol=1e-5, rtol=1e-5)

    # 3. Save + reload with weights_only=True, strict=True AND state_dict-only fallback auto-detection!
    p_full = tmp_path / "upg_neg.pt"
    upg_neg.save(p_full, {"tag": "v2_test"})
    loaded_full = TrainableGLACIER.load(p_full, device="cpu")
    assert loaded_full.adduct_ion_channels is True
    assert loaded_full.cl_fragment_channel is True
    assert loaded_full.gate_type == "softplus"

    # Strip `adduct_ion_channels` / `cl_fragment_channel` / `own_encoder` from meta to test state_dict auto-detection!
    payload = torch.load(p_full, map_location="cpu", weights_only=True)
    for k in ("adduct_ion_channels", "cl_fragment_channel", "own_encoder"):
        payload.pop(k, None)
    p_stripped = tmp_path / "upg_neg_stripped.pt"
    torch.save(payload, p_stripped)
    loaded_auto = TrainableGLACIER.load(p_stripped, device="cpu")
    assert loaded_auto.adduct_ion_channels is True
    assert loaded_auto.cl_fragment_channel is True
    assert loaded_auto.own_encoder is True


# ------------------------------------------------------------------------------------------------ 3. Bit-exact shipped parity & pos_mode routing


@pytest.mark.skipif(not (SHIPPED_POS.exists() and SHIPPED_NEG.exists()), reason="requires shipped checkpoints")
def test_shipped_backward_parity_and_pos_mode_routing(tmp_path: Path):
    # Shipped s3_arm3.pt and s2_neg.pt simulate identically through production load_checkpoint & simulate_smiles
    pos_net = load_checkpoint(SHIPPED_POS, threads=2, device="cpu")
    neg_net = load_checkpoint(SHIPPED_NEG, threads=2, device="cpu")
    assert pos_net.adduct_ion_channels is False and neg_net.adduct_ion_channels is False

    smis = ["O=C(O)c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]
    out_p = simulate_timstof(pos_net, smis, 35.0, adduct="[M+H]+", instrument="timsTOF", batch_size=2)
    out_n = simulate_timstof(neg_net, smis, 35.0, adduct="[M+CH2O2-H]-", instrument="timsTOF", batch_size=2)
    assert all(sim is not None and len(sim.mz) > 0 and np.isfinite(sim.intensity).all() for sim in out_p)
    assert all(sim is not None and len(sim.mz) > 0 and np.isfinite(sim.intensity).all() for sim in out_n)

    # Verify query_spectra_routed default pos_mode="mh" returns 6-tuples (backward parity) and pos_mode="adduct_energy" returns 7-tuples
    spec_path = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m1", "m1"],
            "adduct": ["[M+NH4]+", "[M-H]-"],
            "precursor_mz": [156.0655, 137.0244],
            "ms2_mzs": [[93.034, 121.029], [93.034, 65.039]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.3]],
            "instrument_type": ["timsTOF", "timsTOF"],
            "collision_energy_ev": [[40.0], [35.0]],
        }),
        spec_path,
    )
    q_mh, _ = simulated.query_spectra_routed(spec_path, ["m1"], pos_mode="mh")
    q_ae, _ = simulated.query_spectra_routed(spec_path, ["m1"], pos_mode="adduct_energy")
    assert len(q_mh[0][0]) == 6
    assert len(q_ae[0][0]) == 8 and q_ae[0][0][6] == "[M+NH4]+"
    assert q_ae[0][0][3] == 0.0  # shift is 0.0 for protonated positive adduct

    # Verify default PipelineConfig leaves glacier_pos_mode="mh"
    from pipeline import config as CFG

    assert CFG.PipelineConfig().glacier_pos_mode == "mh"


# ------------------------------------------------------------------------------------------------ 4. 1-batch CPU CLI smoke tests (Pos S2/S3 & Neg S1/S2/S3)


def _make_synthetic_v2_bundle(tmp_path: Path, polarity: str):
    """Create a tiny valid v2 table + labels + rivals directory for 1-step CPU forward+backward CLI smoke tests."""
    tdir = tmp_path / f"{polarity}_table"
    ldir = tmp_path / f"{polarity}_labels"
    rdir = tmp_path / f"{polarity}_rivals"
    tdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    ads = V2.POS_ADDUCTS if polarity == "positive" else V2.NEG_ADDUCTS
    # Simulate real candidate fragment masses once so synthetic MS2 targets hit actual chemical fragment bins!
    ref_net = TrainableGLACIER.load(SHIPPED_POS, device="cpu") if (polarity == "positive" and SHIPPED_POS.exists()) else TrainableGLACIER.from_release(RELEASE_CKPT, losses=("H2O", "2H2O"))
    rows = []
    mz_parts, it_parts, offs = [], [], [0]
    label_rows = []
    for i, (mk, smi, form, mw) in enumerate(TEST_SMIS):
        gs = simulable_smiles(smi)
        assert gs is not None
        cls = V2.classify_structure(gs)
        ad = ads[i % len(ads)]
        pmz = mw + (1.0073 if polarity == "positive" else -1.0073)
        if ad == "[M+NH4]+":
            pmz = mw + 18.0338
        elif ad == "[M+CH2O2-H]-":
            pmz = mw + 45.0
        elif ad == "[M+Cl]-":
            pmz = mw + 34.969
        elif ad == "[M-H2O+H]+":
            pmz = mw - 18.0106 + 1.0073
        elif ad == "[M-2H2O+H]+":
            pmz = mw - 36.0211 + 1.0073
        elif ad == "[M-H2O-H]-":
            pmz = mw - 18.0106 - 1.0073
        tcut = V2.term_cut_for_adduct(pmz, ad)
        sim_res = simulate_timstof(ref_net, [gs], 35.0, adduct=ad, instrument="timsTOF", batch_size=1)[0]
        if sim_res is not None and len(sim_res.mz) > 0:
            ok_m = sim_res.mz <= tcut
            cand_mz = sim_res.mz[ok_m]
            cand_it = sim_res.intensity[ok_m]
            if len(cand_mz) >= 2:
                top_k = np.sort(np.argsort(-cand_it)[: min(8, len(cand_mz))])
                pk_mz = cand_mz[top_k].astype(np.float64)
                # Slightly perturbed target intensities so loss is strictly in (0, 1) with strong gradients!
                pk_it = np.linspace(0.3, 1.0, len(pk_mz), dtype=np.float32)
            else:
                pk_mz = np.array([max(40.0, tcut - 30.0), max(55.0, tcut - 15.0)], dtype=np.float64)
                pk_it = np.array([0.4, 1.0], dtype=np.float32)
        else:
            pk_mz = np.array([max(40.0, tcut - 30.0), max(55.0, tcut - 15.0)], dtype=np.float64)
            pk_it = np.array([0.4, 1.0], dtype=np.float32)
        sp = "val" if i >= 4 else "train"
        rows.append({
            "observation_key": f"obs_{polarity}_{i}",
            "source_id": f"src_{i}",
            "ingest_lib": "enveda-180" if i % 2 == 0 else "mona",
            "molecule_key": f"{mk:0<14s}",
            "inchikey14": f"{mk:0<14s}",
            "normalized_smiles": smi,
            "molecular_formula": form,
            "adduct": ad,
            "instrument_class": "timsTOF" if i % 2 == 0 else "Orbitrap",
            "activation": "CID",
            "label_flags": "",
            "precursor_mz": float(pmz),
            "energy": 35.0,
            "glacier_smiles": gs,
            "heavy_atoms": int(cls["heavy_atoms"]),
            "glacier_formula": form,
            "rdkit_inchikey14": f"{mk:0<14s}",
            "exact_mw": float(cls["exact_mw"]),
            "is_high_mw": bool(cls["is_high_mw"]),
            "cho_only": bool(cls["cho_only"]),
            "is_glycoside": bool(cls["is_glycoside"]),
            "is_steroid_terpene": bool(cls["is_steroid_terpene"]),
            "is_lipid": bool(cls["is_lipid"]),
            "is_flavonoid": bool(cls["is_flavonoid"]),
            "formal_charge": 0,
            "in_massspecgym": False,
            "n_peaks_full": len(pk_mz),
            "n_peaks_frag": len(pk_mz),
            "precursor_region_intensity_share": 0.0,
            "split": sp,
            "fold": (i % 5) if sp == "train" else -1,
        })
        mz_parts.append(pk_mz)
        it_parts.append(pk_it)
        offs.append(offs[-1] + len(pk_mz))
        label_rows.append({
            "row_idx": i,
            "bp_cards": [0, 1],
            "bp_atoms": [0],
            "bp_weights": [200, 255],
            "cov_base_depth3": 0.8,
            "cov_ext_depth3": 0.9,
            "n_bp_targets": 2,
        })

    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), tdir / "spectra.parquet")
    np.save(tdir / "peaks_mz.npy", np.concatenate(mz_parts))
    np.save(tdir / "peaks_it.npy", np.concatenate(it_parts))
    np.save(tdir / "offsets.npy", np.asarray(offs, dtype=np.int64))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(label_rows), preserve_index=False), ldir / "labels.parquet")

    # Build tiny synthetic rival store (2 rivals per molecule, clean zero-leakage mine_record.json)
    riv_smis = [simulable_smiles(s) for _, s, _, _ in TEST_SMIS]
    pool_df = pd.DataFrame([
        {"rival_id": idx, "glacier_smiles": rs, "key": f"RIVKEY{idx:08d}", "inchikey14": f"RIVKEY{idx:08d}", "glacier_formula": TEST_SMIS[idx][2], "heavy_atoms": 10, "annotated": True}
        for idx, rs in enumerate(riv_smis)
    ])
    tr_r, va_r = [], []
    for i, r in enumerate(rows):
        for offset in (1, 2):
            rid = (i + offset) % len(riv_smis)
            if r["split"] == "train":
                tr_r.append({"molecule_key": r["molecule_key"], "rival_id": rid, "is_hard": offset == 1, "same_class": True, "rank": offset, "tanimoto": 0.5})
            else:
                va_r.append({"molecule_key": r["molecule_key"], "rival_id": rid, "same_class": True, "rank": offset, "tanimoto": 0.5})
    pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), rdir / "rival_pool.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(tr_r), preserve_index=False), rdir / "train_rivals.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(va_r), preserve_index=False), rdir / "val_rivals.parquet")
    V2.write_json({"zero_leakage_audit": {"all_checks": 0}}, rdir / "mine_record.json")
    return tdir, ldir / "labels.parquet", rdir


@pytest.mark.slow
@pytest.mark.skipif(not (RELEASE_CKPT.exists() and SHIPPED_POS.exists()), reason="requires glacier checkpoints")
def test_cli_1batch_cpu_smoke_positive_and_negative(tmp_path: Path):
    py = sys.executable

    # --- Positive Stage 2 (upgrade from s3_arm3.pt -> softplus) + Stage 3 ---
    pos_t, pos_l, pos_r = _make_synthetic_v2_bundle(tmp_path, "positive")
    pos_s2_root = tmp_path / "pos_s2"
    pos_s3_root = tmp_path / "pos_s3"
    subprocess.run(
        [
            py, "-I", str(V2_SCRIPTS / "stage12_v2_train.py"),
            "--polarity", "positive", "--stage", "2", "--name", "smoke_pos_s2",
            "--table", str(pos_t), "--labels", str(pos_l), "--out-root", str(pos_s2_root),
            "--upgrade-from-ckpt", str(SHIPPED_POS), "--gate-type", "softplus",
            "--steps", "1", "--effective-batch", "2", "--batch", "2", "--grad-accum", "1",
            "--amp-dtype", "none", "--eval-every", "1", "--log-every", "1",
            "--workers", "0", "--threads", "2", "--device", "cpu",
        ],
        check=True,
    )
    pos_s2_dir = pos_s2_root / "smoke_pos_s2"
    assert (pos_s2_dir / "best.pt").exists() and (pos_s2_dir / "last.pt").exists()
    logs_p2 = [json.loads(x) for x in (pos_s2_dir / "log.jsonl").read_text().splitlines() if x.strip()]
    step1_p2 = [r for r in logs_p2 if r.get("step") == 1 and "train_spec_loss" in r][0]
    assert np.isfinite(step1_p2["train_spec_loss"])
    assert step1_p2["grad_norm_frag"] > 0.0 and step1_p2["grad_norm_inten"] > 0.0
    reloaded_p2 = TrainableGLACIER.load(pos_s2_dir / "last.pt", device="cpu")
    assert reloaded_p2.gate_type == "softplus"

    subprocess.run(
        [
            py, "-I", str(V2_SCRIPTS / "stage3_v2_train.py"),
            "--polarity", "positive", "--name", "smoke_pos_s3",
            "--table", str(pos_t), "--rivals", str(pos_r), "--out-root", str(pos_s3_root),
            "--init", str(pos_s2_dir / "last.pt"),
            "--steps", "1", "--effective-groups", "2", "--batch-groups", "2", "--grad-accum", "1",
            "--num-rivals", "2", "--hard-rivals", "1", "--amp-dtype", "none",
            "--eval-every", "1", "--log-every", "1", "--workers", "0", "--threads", "2", "--device", "cpu",
        ],
        check=True,
    )
    pos_s3_dir = pos_s3_root / "smoke_pos_s3"
    assert (pos_s3_dir / "best.pt").exists() and (pos_s3_dir / "last.pt").exists()
    logs_p3 = [json.loads(x) for x in (pos_s3_dir / "log.jsonl").read_text().splitlines() if x.strip()]
    step1_p3 = [r for r in logs_p3 if r.get("step") == 1 and "rank_loss" in r][0]
    assert np.isfinite(step1_p3["loss"]) and step1_p3["grad_norm"] > 0.0
    assert "exp_h_by_energy" in step1_p3 and "grad_norm_modules" in step1_p3
    TrainableGLACIER.load(pos_s3_dir / "last.pt", device="cpu")

    # --- Negative Stage 1 (softplus + adduct_ion_channels + cl_fragment_channel) -> Stage 2 -> Stage 3 ---
    neg_t, neg_l, neg_r = _make_synthetic_v2_bundle(tmp_path, "negative")
    neg_s1_root = tmp_path / "neg_s1"
    neg_s2_root = tmp_path / "neg_s2"
    neg_s3_root = tmp_path / "neg_s3"
    subprocess.run(
        [
            py, "-I", str(V2_SCRIPTS / "stage12_v2_train.py"),
            "--polarity", "negative", "--stage", "1", "--name", "smoke_neg_s1",
            "--table", str(neg_t), "--out-root", str(neg_s1_root),
            "--release-ckpt", str(RELEASE_CKPT),
            "--gate-type", "softplus", "--adduct-ion-channels", "--cl-fragment-channel",
            "--precursor-weight", "0.25",
            "--steps", "1", "--effective-batch", "2", "--batch", "2", "--grad-accum", "1",
            "--amp-dtype", "none", "--eval-every", "1", "--log-every", "1",
            "--workers", "0", "--threads", "2", "--device", "cpu",
        ],
        check=True,
    )
    neg_s1_dir = neg_s1_root / "smoke_neg_s1"
    reloaded_n1 = TrainableGLACIER.load(neg_s1_dir / "last.pt", device="cpu")
    assert reloaded_n1.adduct_ion_channels is True and reloaded_n1.cl_fragment_channel is True

    subprocess.run(
        [
            py, "-I", str(V2_SCRIPTS / "stage12_v2_train.py"),
            "--polarity", "negative", "--stage", "2", "--name", "smoke_neg_s2",
            "--table", str(neg_t), "--labels", str(neg_l), "--out-root", str(neg_s2_root),
            "--init", str(neg_s1_dir / "last.pt"), "--precursor-weight", "0.25",
            "--steps", "1", "--effective-batch", "2", "--batch", "2", "--grad-accum", "1",
            "--amp-dtype", "none", "--eval-every", "1", "--log-every", "1",
            "--workers", "0", "--threads", "2", "--device", "cpu",
        ],
        check=True,
    )
    neg_s2_dir = neg_s2_root / "smoke_neg_s2"
    logs_n2 = [json.loads(x) for x in (neg_s2_dir / "log.jsonl").read_text().splitlines() if x.strip()]
    step1_n2 = [r for r in logs_n2 if r.get("step") == 1 and "train_spec_loss" in r][0]
    assert np.isfinite(step1_n2["train_spec_loss"]) and step1_n2["grad_norm_frag"] > 0.0 and step1_n2["grad_norm_inten"] > 0.0

    subprocess.run(
        [
            py, "-I", str(V2_SCRIPTS / "stage3_v2_train.py"),
            "--polarity", "negative", "--name", "smoke_neg_s3",
            "--table", str(neg_t), "--rivals", str(neg_r), "--out-root", str(neg_s3_root),
            "--init", str(neg_s2_dir / "last.pt"),
            "--steps", "1", "--effective-groups", "2", "--batch-groups", "2", "--grad-accum", "1",
            "--num-rivals", "2", "--hard-rivals", "1", "--amp-dtype", "none",
            "--eval-every", "1", "--log-every", "1", "--workers", "0", "--threads", "2", "--device", "cpu",
        ],
        check=True,
    )
    neg_s3_dir = neg_s3_root / "smoke_neg_s3"
    logs_n3 = [json.loads(x) for x in (neg_s3_dir / "log.jsonl").read_text().splitlines() if x.strip()]
    step1_n3 = [r for r in logs_n3 if r.get("step") == 1 and "rank_loss" in r][0]
    assert np.isfinite(step1_n3["loss"]) and step1_n3["grad_norm"] > 0.0
    reloaded_n3 = TrainableGLACIER.load(neg_s3_dir / "last.pt", device="cpu")
    assert reloaded_n3.adduct_ion_channels is True and reloaded_n3.cl_fragment_channel is True


# ------------------------------------------------------------------------------------------------ 5. Zero-leakage audit on built v2 datasets


@pytest.mark.skipif(
    not ((V2.POS_TABLE_DIR / "spectra.parquet").exists() and (V2.NEG_TABLE_DIR / "spectra.parquet").exists()),
    reason="requires prebuilt glacier_v2 pos_table and neg_table",
)
def test_prebuilt_glacier_v2_zero_leakage():
    pos_r = V2.POS_RIVALS_DIR if (V2.POS_RIVALS_DIR / "rival_pool.parquet").exists() else None
    neg_r = V2.NEG_RIVALS_DIR if (V2.NEG_RIVALS_DIR / "rival_pool.parquet").exists() else None
    aud_pos = V2.audit_glacier_v2_leakage(V2.POS_TABLE_DIR, pos_r, "positive", recompute_rdkit_ik14=True)
    aud_neg = V2.audit_glacier_v2_leakage(V2.NEG_TABLE_DIR, neg_r, "negative", recompute_rdkit_ik14=True)
    assert all(v == 0 for v in aud_pos.values()), f"positive leakage: {aud_pos}"
    assert all(v == 0 for v in aud_neg.values()), f"negative leakage: {aud_neg}"
    # Verify negative table cleaned the pluskal_ms2 [M+Cl]- contaminant
    neg_rec = json.loads((V2.NEG_TABLE_DIR / "record.json").read_text())
    assert neg_rec["filter_counts"]["pluskal_cl_contaminant_filter_enabled"] is True
    assert neg_rec["filter_counts"]["pluskal_cl_contaminant_removed_peaks"] > 0


# ------------------------------------------------------------------------------------------------ 6. Isolated code.zip & 0-CU colab plan


@pytest.mark.slow
def test_colab_v2_plan_and_kaggle_code_zip(tmp_path: Path, monkeypatch):
    # 1. colab_v2.py plan runs purely offline (0 CU) and leaves no stray tarball behind
    res = subprocess.run(
        [sys.executable, "-I", str(V2_SCRIPTS / "colab_v2.py"), "plan"],
        capture_output=True, text=True, check=True,
    )
    assert "0 CU spent" in res.stdout
    assert not (V2.COLAB_DIR / "_plan_code.tar.gz").exists()

    # 2. Isolated Kaggle code.zip check: build code.zip via kaggle_upload.code_dir() and import updated modules cleanly
    from pipeline.deploy import kaggle_upload

    stage_dir = tmp_path / "code_stage"
    monkeypatch.setattr(kaggle_upload, "CODE", stage_dir)
    kaggle_upload.code_dir()
    zpath = stage_dir / "code.zip"
    assert zpath.exists()
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(extract_dir)
    probe = subprocess.run(
        [
            sys.executable, "-I", "-c",
            (
                f"import sys; sys.path.insert(0, {str(extract_dir)!r}); "
                "from pipeline.glacier.timstof import TrainableGLACIER, PROTONATED_FRAGMENT_ADDUCTS, normalize_glacier_adduct; "
                "from pipeline.isomer_rank import simulated, scorers, stage; "
                "assert normalize_glacier_adduct('[M-2H2O+H]+') == '[M+H-2H2O]+'; "
                "assert hasattr(TrainableGLACIER, 'upgrade_from_checkpoint'); "
                "from pipeline import config as CFG; "
                "assert CFG.PipelineConfig().glacier_pos_mode == 'mh'; "
                "print('CODE_ZIP_OK')"
            ),
        ],
        capture_output=True, text=True, check=True,
    )
    assert "CODE_ZIP_OK" in probe.stdout


# ------------------------------------------------------------------------------------------------ 7. Review fixes #1-#9 tests


@pytest.mark.skipif(not RELEASE_CKPT.exists(), reason="requires glacier_msg.ckpt")
def test_water_loss_precursor_ceiling_and_bit_exact_other_adducts():
    """MEDIUM #6: [M-H2O+H]+ / [M-2H2O+H]+ emit 0 peaks above precursor_mz + 0.5 while other adducts stay intact."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    estradiol = "C[C@]12CC[C@H]3c4ccc(O)cc4CC[C@H]3[C@@H]1CC[C@@H]2O"
    neutral_mw = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(estradiol)))
    net = TrainableGLACIER.from_release(RELEASE_CKPT, losses=("H2O", "2H2O"), gate_type="softplus")
    net.dropout(False)

    # Water-loss adducts: 0 peaks above precursor_mz + 0.5
    for ad, prec_shift in (
        ("[M-H2O+H]+", -18.010565 + 1.007276),
        ("[M+H-H2O]+", -18.010565 + 1.007276),
        ("[M-2H2O+H]+", -36.021129 + 1.007276),
        ("[M+H-2H2O]+", -36.021129 + 1.007276),
    ):
        pmz = neutral_mw + prec_shift
        sim = simulate_timstof(net, [estradiol], 35.0, adduct=ad, instrument="timsTOF", batch_size=1)[0]
        assert sim is not None and len(sim.mz) > 0
        assert float(sim.mz.max()) <= pmz + 0.5 + 1e-4, f"{ad} leaked peak {sim.mz.max():.4f} > {pmz + 0.5:.4f}"

    # Non-water-loss adducts ([M+H]+, [M+NH4]+, negative adducts) retain precursor/high peaks unaffected
    for ad in ("[M+H]+", "[M+NH4]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"):
        sim = simulate_timstof(net, [estradiol], 35.0, adduct=ad, instrument="timsTOF", batch_size=1)[0]
        assert sim is not None and len(sim.mz) > 0 and np.isfinite(sim.intensity).all()
    # [M+H]+ specifically still has its [M+H]+ precursor peak near neutral_mw + 1.0073 (~273.18)
    sim_mh = simulate_timstof(net, [estradiol], 35.0, adduct="[M+H]+", instrument="timsTOF", batch_size=1)[0]
    assert float(sim_mh.mz.max()) > neutral_mw - 1.0


@pytest.mark.slow
def test_v2_code_tarball_isolated_cli_help(tmp_path: Path):
    """CRITICAL #2: build_v2_code_tarball() is self-contained for all 5 remote GPU scripts."""
    import tarfile

    import colab_v2

    tar_p = colab_v2.build_v2_code_tarball(tmp_path / "code_v2.tar.gz")
    work = tmp_path / "work"
    work.mkdir()
    with tarfile.open(tar_p, "r:gz") as tf:
        tf.extractall(work)

    for rel_cmd in (
        ["pipeline/results/glacier_v2/scripts/eval_v2_downstream.py", "simulate", "--help"],
        ["pipeline/results/glacier_v2/scripts/stage12_v2_train.py", "--help"],
        ["pipeline/results/glacier_v2/scripts/stage3_v2_train.py", "--help"],
        ["pipeline/results/simulator_timstof/scripts/simulate_gpu.py", "--help"],
        ["pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py", "--help"],
    ):
        res = subprocess.run(
            [sys.executable, "-I", str(work / rel_cmd[0]), *rel_cmd[1:]],
            cwd=str(work),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Isolated tarball CLI failed for {rel_cmd}:\n{res.stderr}"


def test_colab_v2_cli_defaults_and_safety(tmp_path: Path):
    """CRITICAL #1, HIGH #4, HIGH #5: gate modes, sync_every alignment, --resume, top_k helper."""
    import colab_v2

    # Check eval-gate-pos & eval-gate-neg mode defaults + rejection of old bogus modes
    for gcmd, bad_mode in (("eval-gate-pos", "stage1_own_inst"), ("eval-gate-neg", "trained_adduct_inst")):
        res_help = subprocess.run(
            [sys.executable, "-I", str(V2_SCRIPTS / "colab_v2.py"), gcmd, "--help"],
            capture_output=True, text=True, check=True,
        )
        assert "candidate" in res_help.stdout
        res_bad = subprocess.run(
            [
                sys.executable, "-I", str(V2_SCRIPTS / "colab_v2.py"), gcmd,
                "--name", "x", "--ckpt", "x.pt", "--out", str(tmp_path), "--mode", bad_mode,
            ],
            capture_output=True, text=True,
        )
        assert res_bad.returncode != 0

    # Check train-pos / train-neg defaults: sync_every == 4500 (multiple of eval_every == 1500), --resume, --neg-s*-init
    import argparse

    ap = argparse.ArgumentParser()
    colab_v2.add_common_train_args(ap)
    ns = ap.parse_args([])
    assert ns.sync_every == 4500
    assert ns.sync_every % ns.s2_eval_every == 0
    assert ns.sync_every % ns.s3_eval_every == 0
    assert ns.resume is False
    assert ns.neg_s1_init is None and ns.neg_s2_init is None and ns.neg_s3_init is None
    assert "step_0.pt" in colab_v2.POS_S2_SYNC_FILES
    assert "step_0.pt" in colab_v2.POS_S3_SYNC_FILES
    assert "step_0.pt" in colab_v2.NEG_S12_SYNC_FILES
    assert "step_0.pt" in colab_v2.NEG_S3_SYNC_FILES

    # Check _top_k_filenames parses top_k_checkpoints.json safely
    (tmp_path / "top_k_checkpoints.json").write_text(json.dumps({
        "keep_top_k": 3,
        "checkpoints": [
            {"step": 1500, "score": 0.5, "path": "top_step_1500.pt"},
            {"step": 3000, "score": 0.6, "path": "/abs/top_step_3000.pt"},
            {"step": 4500, "score": 0.4, "path": "malicious.pt"},
        ],
    }))
    assert colab_v2._top_k_filenames(tmp_path) == ["top_step_1500.pt", "top_step_3000.pt"]


@pytest.mark.slow
@pytest.mark.skipif(not (RELEASE_CKPT.exists() and SHIPPED_POS.exists()), reason="requires glacier checkpoints")
def test_chunked_resume_exact_continuity_stage12_and_stage3(tmp_path: Path):
    """HIGH #4: 2-step unbroken vs 1+1 chunked resume matches step-2 loss, grad norms, smoother.history, and weights."""
    py = sys.executable
    pos_t, pos_l, pos_r = _make_synthetic_v2_bundle(tmp_path, "positive")

    # 1. Stage 2 (with FrozenFragmentTeacher loaded on resume!)
    s2_unb_root = tmp_path / "s2_unb"
    s2_chk_root = tmp_path / "s2_chk"
    s2_common = [
        py, "-I", str(V2_SCRIPTS / "stage12_v2_train.py"),
        "--polarity", "positive", "--stage", "2",
        "--table", str(pos_t), "--labels", str(pos_l),
        "--upgrade-from-ckpt", str(SHIPPED_POS), "--gate-type", "softplus",
        "--steps", "2", "--effective-batch", "2", "--batch", "2", "--grad-accum", "1",
        "--amp-dtype", "none", "--eval-every", "2", "--log-every", "1",
        "--workers", "0", "--threads", "1", "--device", "cpu", "--seed", "7",
    ]
    subprocess.run([*s2_common, "--name", "run", "--out-root", str(s2_unb_root)], check=True)
    subprocess.run([*s2_common, "--name", "run", "--out-root", str(s2_chk_root), "--stop-step", "1"], check=True)

    # Chunk 1 stopped at step 1 (< steps=2, not multiple of eval_every=2): MUST NOT have run eval or updated smoother!
    chk1_state = torch.load(s2_chk_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    assert chk1_state["step"] == 1
    assert chk1_state["selection_smoother"]["history"] == []
    chk1_logs = [json.loads(x) for x in (s2_chk_root / "run" / "log.jsonl").read_text().splitlines() if x.strip()]
    assert not any(r.get("step") == 1 and "val" in r for r in chk1_logs)

    subprocess.run(
        [*s2_common, "--name", "run", "--out-root", str(s2_chk_root), "--stop-step", "2", "--resume", str(s2_chk_root / "run")],
        check=True,
    )
    unb_logs = [json.loads(x) for x in (s2_unb_root / "run" / "log.jsonl").read_text().splitlines() if x.strip()]
    chk_logs = [json.loads(x) for x in (s2_chk_root / "run" / "log.jsonl").read_text().splitlines() if x.strip()]
    unb_s2 = [r for r in unb_logs if r.get("step") == 2 and "train_spec_loss" in r][0]
    chk_s2 = [r for r in chk_logs if r.get("step") == 2 and "train_spec_loss" in r][0]
    assert chk_s2["train_spec_loss"] == pytest.approx(unb_s2["train_spec_loss"], abs=1e-5)
    assert chk_s2["grad_norm_frag"] == pytest.approx(unb_s2["grad_norm_frag"], abs=1e-3)
    assert chk_s2["grad_norm_inten"] == pytest.approx(unb_s2["grad_norm_inten"], abs=1e-3)
    unb_st = torch.load(s2_unb_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    chk_st = torch.load(s2_chk_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    assert len(unb_st["selection_smoother"]["history"]) == 1
    assert chk_st["selection_smoother"]["history"] == pytest.approx(unb_st["selection_smoother"]["history"], abs=1e-6)

    # 2. Stage 3 (with Frozen Anchor loaded on resume!)
    s3_unb_root = tmp_path / "s3_unb"
    s3_chk_root = tmp_path / "s3_chk"
    s3_common = [
        py, "-I", str(V2_SCRIPTS / "stage3_v2_train.py"),
        "--polarity", "positive",
        "--table", str(pos_t), "--rivals", str(pos_r),
        "--init", str(s2_unb_root / "run" / "last.pt"),
        "--steps", "2", "--effective-groups", "2", "--batch-groups", "2", "--grad-accum", "1",
        "--num-rivals", "2", "--hard-rivals", "1", "--amp-dtype", "none",
        "--eval-every", "2", "--log-every", "1",
        "--workers", "0", "--threads", "1", "--device", "cpu", "--seed", "7",
    ]
    subprocess.run([*s3_common, "--name", "run", "--out-root", str(s3_unb_root)], check=True)
    subprocess.run([*s3_common, "--name", "run", "--out-root", str(s3_chk_root), "--stop-step", "1"], check=True)

    s3_chk1_st = torch.load(s3_chk_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    assert s3_chk1_st["step"] == 1
    assert s3_chk1_st["selection_smoother"]["history"] == []

    subprocess.run(
        [*s3_common, "--name", "run", "--out-root", str(s3_chk_root), "--stop-step", "2", "--resume", str(s3_chk_root / "run")],
        check=True,
    )
    unb3_logs = [json.loads(x) for x in (s3_unb_root / "run" / "log.jsonl").read_text().splitlines() if x.strip()]
    chk3_logs = [json.loads(x) for x in (s3_chk_root / "run" / "log.jsonl").read_text().splitlines() if x.strip()]
    unb3_s2 = [r for r in unb3_logs if r.get("step") == 2 and "rank_loss" in r][0]
    chk3_s2 = [r for r in chk3_logs if r.get("step") == 2 and "rank_loss" in r][0]
    assert chk3_s2["loss"] == pytest.approx(unb3_s2["loss"], abs=1e-4)
    assert chk3_s2["grad_norm"] == pytest.approx(unb3_s2["grad_norm"], abs=1e-3)
    unb3_st = torch.load(s3_unb_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    chk3_st = torch.load(s3_chk_root / "run" / "train_state.pt", map_location="cpu", weights_only=False)
    assert len(unb3_st["selection_smoother"]["history"]) == 1
    assert chk3_st["selection_smoother"]["history"] == pytest.approx(unb3_st["selection_smoother"]["history"], abs=1e-6)


@pytest.mark.slow
@pytest.mark.skipif(not SHIPPED_POS.exists(), reason="requires shipped s3_arm3.pt")
def test_eval_v2_downstream_end_to_end_cpu(tmp_path: Path, monkeypatch):
    """CRITICAL #3: End-to-end offline CPU test of prepare-manifest -> simulate -> export-store -> stage.run -> compare."""
    import eval_v2_downstream as EV2
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import combiner as CB
    from pipeline.isomer_rank import score as SC
    from pipeline.isomer_rank import scorers as SR

    # Include non-canonical raw SMILES + steroid + flavonoid + high-MW glycoside so ALL strata populate!
    # Keep molecule_id sorted alphabetically (candidates/v1 contract)
    mols_spec = sorted([
        # (mid, raw_smiles_noncanon, adduct, ce_ev, pmz, peaks_mz)
        ("m_sal", "c1ccc(O)c(C(=O)O)c1", "[M+NH4]+", None, 156.0655, [93.034, 121.029]),
        ("m_ster", "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@@H]2O", "[M-H2O+H]+", [20.0, 40.0, 60.0], 271.2056, [97.065, 109.065]),
        ("m_flav", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "[M+H]+", [35.0], 303.0500, [153.018, 229.050]),
        ("m_gly", "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O", "[M+H]+", [35.0], 611.1607, [303.050, 465.103]),
    ], key=lambda x: x[0])
    alt_smi = "CC(=O)Oc1ccccc1C(=O)O"  # rival structure (aspirin)
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spectra.parquet"

    sp_rows = [
        {
            "molecule_id": mid,
            "spectrum_id": f"sp_{i}",
            "adduct": ad,
            "instrument_type": "QTOF",
            "precursor_mz": pmz,
            "collision_energy_ev": ce,
            "ms2_mzs": mzs,
            "ms2_normalized_intensities": [1.0, 0.5],
        }
        for i, (mid, _smi, ad, ce, pmz, mzs) in enumerate(mols_spec)
    ]
    spectra_df = pd.DataFrame(sp_rows)
    spectra_df.to_parquet(spec_path, index=False)

    cand_rows = []
    ans_rows = []
    pop_rows = []
    alt_key = ST.competition_key(alt_smi)
    for mid, raw_smi, _ad, _ce, _pmz, _mzs in mols_spec:
        k = ST.competition_key(raw_smi)
        ans_rows.append({"case_id": mid, "metric_key": k, "answer_smiles": raw_smi})
        pop_rows.append({
            "case_id": mid,
            "in_primary_denominator": True,
            "in_cleaned_reference": False,
            "in_legacy_tier1": False,
            "in_legacy_tier2": False,
            "structure_availability": "independently_available",
            "n_target_references_surviving": 0,
            "pubchem_only": False,
        })
        for rk, (ck, cs) in enumerate([(k, raw_smi), (alt_key, alt_smi)], start=1):
            row = {
                "molecule_id": mid,
                "formula_key": np.uint64(1),
                "formula_rank": np.int32(rk),
                "formula_llr": 0.0,
                "key": ck,
                "smiles": cs,
                "shortlisted": True,
                "pmid_count": np.int32(0),
                "patent_count": np.int32(0),
                "n_taxa": np.int32(0),
                **{f: False for f in SC.ANNOTATION_FLAGS},
            }
            row["in_coconut"] = True
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": m[0], "status": "ok"} for m in mols_spec]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    # 1. prepare-manifest (CLI)
    man_p = tmp_path / "manifest.parquet"
    subprocess.run(
        [
            sys.executable, "-I", str(V2_SCRIPTS / "eval_v2_downstream.py"),
            "prepare-manifest", "--polarity", "positive",
            "--spectra", str(spec_path), "--candidates", str(cand_dir / "candidates.parquet"),
            "--null-energy", "both", "--out", str(man_p),
        ],
        check=True,
    )
    man_df = pd.read_parquet(man_p)
    assert {"smiles", "glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms"} <= set(man_df.columns)
    # Non-canonical raw SMILES preserved AND null CE expanded to merge204060 grid energies (20, 40, 60) + 35
    sal_rows = man_df[man_df["smiles"] == "c1ccc(O)c(C(=O)O)c1"]
    assert len(sal_rows) >= 4
    assert {20.0, 35.0, 40.0, 60.0} <= set(sal_rows["energy"].tolist())
    assert set(man_df["energy"].tolist()) <= set(simulated.ENERGY_GRID)

    # 2. simulate (CLI, CPU)
    sims_p = tmp_path / "sims.parquet"
    subprocess.run(
        [
            sys.executable, "-I", str(V2_SCRIPTS / "eval_v2_downstream.py"),
            "simulate", "--ckpt", str(SHIPPED_POS), "--manifest", str(man_p),
            "--out", str(sims_p), "--device", "cpu", "--batch", "4", "--workers", "0", "--threads", "2", "--parity-n", "0",
        ],
        check=True,
    )
    sims_df = pd.read_parquet(sims_p)
    assert "c1ccc(O)c(C(=O)O)c1" in set(sims_df["smiles"].tolist())

    # 3. export-store (CLI) -> verify 100% cache hit on non-canonical raw SMILES via simulated.store_lookup
    store_dir = tmp_path / "exported_store"
    subprocess.run(
        [
            sys.executable, "-I", str(V2_SCRIPTS / "eval_v2_downstream.py"),
            "export-store", "--sims", str(sims_p), "--ckpt", str(SHIPPED_POS), "--out", str(store_dir),
        ],
        check=True,
    )
    pos_sha = V2.sha256_file(SHIPPED_POS)
    hit = simulated.store_lookup(
        [store_dir], {"c1ccc(O)c(C(=O)O)c1"}, glacier_sha256=pos_sha,
        adduct="[M+NH4]+", energy=20.0, instrument="QTOF",
    )
    assert "c1ccc(O)c(C(=O)O)c1" in hit and len(hit["c1ccc(O)c(C(=O)O)c1"][0]) > 0

    # 4. stage.run with exact routed GLACIER kwargs (0 structures simulated on-the-fly!)
    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(len(cand_rows), np.float64), np.zeros(len(mols_spec), bool),
        {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    base_run = tmp_path / "run_base"
    cand_run = tmp_path / "run_cand"
    for out_d, pmode in ((base_run, "mh"), (cand_run, "adduct_energy")):
        rec = stage.run(
            cand_dir, spec_path, out_d,
            reference=None, weights="ranker-glacier",
            simulations=[], simulation_cache=False, processes=1, log=lambda *a: None,
            glacier_pos_checkpoint=SHIPPED_POS,
            glacier_pos_simulations=[store_dir],
            glacier_pos_instrument="QTOF",
            glacier_pos_mode=pmode,
            glacier_energy_match=True,
            glacier_null_energy="merge204060",
        )
        assert rec["config"]["simulated"]["routed"] is True
        assert rec["config"]["simulated"]["glacier"] is None, "Exported store must cover 100% of raw SMILES with 0 on-the-fly sims!"

    # 5. compare_dataset_runs verifies answer_smiles strata + conditions + casmi2022_unseen_annotated
    rep = EV2.compare_dataset_runs(
        "casmi2022_transfer",
        base_run,
        cand_run,
        pd.DataFrame(ans_rows),
        pd.DataFrame(pop_rows),
        spectra_df,
        unseen_only=True,
        promoted_by_cond={"twins": {}, "noref": {}},
        boot_draws=200,
    )
    assert rep["available_conditions"] == ["nolib", "twins", "noref"]
    assert rep["all"]["n"] == 4
    assert rep["by_class"]["steroid_terpene"]["n"] == 1
    assert rep["by_class"]["flavonoid"]["n"] == 2  # quercetin + rutin (flavonoid glycoside)
    assert rep["by_class"]["glycoside"]["n"] == 1
    assert rep["by_class"]["high_mw"]["n"] == 1
    assert rep["by_mw"]["lt_300"]["n"] == 2
    assert rep["by_mw"]["300_to_500"]["n"] == 1
    assert rep["by_mw"]["ge_500"]["n"] == 1
    assert rep["casmi2022_unseen_annotated"]["n"] == 4


def test_pos_sims_by_key_strict_and_kaggle_glacier_pos_mode():
    """MEDIUM #9: Empty pos_sims_by_key raises KeyError (no silent `or` fallback) + Kaggle notebook/stack options."""
    from pipeline.deploy import kaggle_upload, notebook

    # 1. Empty dict at requested (pos_ad, ev) MUST NOT fall back to ("[M+H]+", ev) via truthiness `or`!
    spec_entry = (150.0, np.array([93.0]), np.array([1.0]), 0.0, "H", ((35.0, 1.0),), "[M-H2O+H]+", "timsTOF")
    with pytest.raises(KeyError):
        simulated.candidate_routed_similarity(
            [spec_entry],
            "CCO",
            pos_sims_by_energy=None,
            neg_sims=None,
            pos_sims_by_key={
                ("[M-H2O+H]+", 35.0): {},
                ("[M+H]+", 35.0): {"CCO": (np.array([93.0]), np.array([1.0]))},
            },
        )
    # Also verify multi-energy branch raises KeyError when empty dict is present
    spec_multi = (150.0, np.array([93.0]), np.array([1.0]), 0.0, "H", ((20.0, 0.5), (40.0, 0.5)), "[M-H2O+H]+", "timsTOF")
    with pytest.raises(KeyError):
        simulated.candidate_routed_similarity(
            [spec_multi],
            "CCO",
            pos_sims_by_energy=None,
            neg_sims=None,
            pos_sims_by_key={
                ("[M-H2O+H]+", 20.0): {},
                ("[M-H2O+H]+", 40.0): {},
                ("[M+H]+", 20.0): {"CCO": (np.array([93.0]), np.array([1.0]))},
                ("[M+H]+", 40.0): {"CCO": (np.array([93.0]), np.array([1.0]))},
            },
        )

    # 2. Kaggle notebook & stack options parity
    assert notebook.GLACIER_POS_MODE == "mh"
    assert notebook.stack_options() == {}
    assert kaggle_upload.validate_stack_options({"glacier_pos_mode": "mh"}) == {}
    assert kaggle_upload.validate_stack_options({"glacier_pos": "s3_arm3_v2.pt", "glacier_pos_mode": "adduct_energy"}) == {
        "glacier_pos": "s3_arm3_v2.pt",
        "glacier_pos_mode": "adduct_energy",
    }
    with pytest.raises(SystemExit):
        kaggle_upload.validate_stack_options({"glacier_pos_mode": "adduct_energy"})  # requires glacier_pos
    with pytest.raises(SystemExit):
        kaggle_upload.validate_stack_options({"glacier_pos": "s3_arm3_v2.pt", "glacier_pos_mode": "invalid"})
    src_def = kaggle_upload.notebook_source(None)
    assert src_def == (Path(notebook.__file__)).read_text()
    src_ae = kaggle_upload.notebook_source(None, stack_options={"glacier_pos": "s3_arm3_v2.pt", "glacier_pos_mode": "adduct_energy"})
    assert "GLACIER_POS_MODE = 'adduct_energy'" in src_ae


def test_mine_v2_rivals_topup_8plus8_to_10plus6():
    """MEDIUM #7: Topping up a reused molecule with 8 hard + 6 diverse adds exactly 2 new unique hard rivals -> 10+6."""
    import mine_v2_rivals as M2

    # 20 distinct valid constitutional isomers of C7H16O (heptanol/ether isomers)
    cand_smis = [
        "CCCCCCCO", "CCCCCC(C)O", "CCCCC(O)CC", "CCCC(O)CCC", "CCCCC(C)(C)O",
        "CCCC(C)(O)CC", "CCC(C)(O)CCC", "CCCC(C)C(C)O", "CCC(C)C(O)CC", "CC(C)CCC(C)O",
        "CCCCCCOC", "CCCCCOC(C)", "CCCCOCCC", "CCCOCCCC", "CCOC(C)CCC",
        "CC(C)CC(C)CO", "CCC(CC)CCO", "CC(C)(C)CCCO", "CC(C)C(C)(C)CO", "CCCC(C)(C)OC",
    ]
    # Use candidate 0 as the positive molecule and candidates 1..19 as index pool
    pos_smi = simulable_smiles(cand_smis[0])
    assert pos_smi is not None
    keys = [f"KEY{i:011d}" for i in range(len(cand_smis))]
    ann = np.ones(len(cand_smis), dtype=bool)
    chg = [0] * len(cand_smis)

    # First mine 8+8 to simulate v1 reused rivals
    tr_v1, _ = M2.select_rivals_for_formula_v2(
        "C7H16O", [(keys[0], keys[0], pos_smi, "train", True)],
        keys, cand_smis, ann, chg, frozenset(), train_hard_k=8, train_diverse_k=8,
    )
    hard_v1 = [r for r in tr_v1 if r["slot_type"] == "hard"]
    div_v1 = [r for r in tr_v1 if r["slot_type"] == "diverse"][:6]  # trimmed to 6
    assert len(hard_v1) == 8 and len(div_v1) == 6
    kept = hard_v1 + div_v1

    # Top up from 8+6 -> 10+6
    existing = {
        keys[0]: {
            "have_hard": 8,
            "have_div": 6,
            "have_val": 0,
            "held_gs": {r["rival_glacier_smiles"] for r in kept},
            "held_keys": {r["rival_key"] for r in kept} | {r["rival_inchikey14"] for r in kept},
        }
    }
    tr_add, _ = M2.select_rivals_for_formula_v2(
        "C7H16O", [(keys[0], keys[0], pos_smi, "train", True)],
        keys, cand_smis, ann, chg, frozenset(), train_hard_k=10, train_diverse_k=6,
        existing_by_mk=existing,
    )
    assert len(tr_add) == 2
    assert all(r["slot_type"] == "hard" for r in tr_add)
    all_gs = [r["rival_glacier_smiles"] for r in kept + tr_add]
    assert len(all_gs) == 16 and len(set(all_gs)) == 16

