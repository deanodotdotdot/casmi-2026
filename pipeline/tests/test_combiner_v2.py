"""Comprehensive CPU unit tests for Wave D (`exp-spectral-combiner-v2`).

Verifies before Phase-2 training/CV/evaluation (0 CU, CPU-only):
  1. Zero-Prior Variance-Locked Spectral Combiner v2 (`linear_vp` & `context_vp`):
     - Exact 0% spectral-weight shrinkage (`std(new_spectral) == std(base_spectral)` within 1e-6),
     - Exact shortlist-mean preservation per molecule (`< 1e-12`),
     - Strict zero-prior allowlist enforcement (refuses prior/NP/identity/formula channels & negative weights),
     - NaN-safe missing-channel routing (within-molecule min fill, correlation-aware missing-channel renorm,
       optional ICEBERG -> GLACIER backfill),
     - Deterministic 5-regime spectrum-only classification & JSON/SHA-256 roundtrip.
  2. Exact 0.473 backward compatibility & shipped Wave C1 `ens4_AB_ema` weight sets.
  3. Multi-FLARE shared-featurization parity (`score_shortlist_multi` == independent `score_shortlist` to < 1e-6).
  4. APRIOR structure-only ionization features, determinism, XGBoost -> pure-NumPy/Numba parity (< 1e-5),
     within-molecule shortlist centering (mean = 0.0), zero-pickle `.json.gz` roundtrip, and 120-row CLI smoke test.
  5. End-to-end `stage.run` with `--spectral-combiner-v2` + `--aprior-model` + multi-FLARE (frozen priors!).
  6. Strict CASMI external lock in `fit_eval_combiner_v2.py` (refuses without `--external` + SHA-256 `dev_locked.json`).
  7. `kaggle_upload.py` `prepare` + `code.zip` boundary isolation (0 `pipeline.results` / `legacy-pipeline` imports!).
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.aprior import ADDUCT_CLASSES, ADDUCT_TO_CLASS
from pipeline.aprior.features import FEATURE_NAMES, N_FEATURES, featurize_smiles_batch, featurize_smiles_one
from pipeline.aprior.model import ApriorGBDTModel
from pipeline.aprior.scorer import score_shortlist as score_aprior_shortlist
from pipeline.flare.model import FlareMaxSimModel
from pipeline.flare.scorer import blend_two_flare_scores, score_shortlist, score_shortlist_multi
from pipeline.isomer_rank import combiner, score, scorers, spectral_combiner_v2 as scv2, stage, weights as W


def _tiny_flare_model(seed: int) -> FlareMaxSimModel:
    torch.manual_seed(seed)
    return FlareMaxSimModel.build(
        d_int=16,
        dreams_args={"d_fourier": 32, "d_peak": 16, "n_layers": 1, "n_heads": 2, "ff_fourier_depth": 1, "ff_fourier_d": 16},
        graphormer_args={
            "num_atom_features": 89,
            "num_degree": 8,
            "num_edge_features": 30,
            "num_spatial": 1025,
            "num_edge_dis": 10,
            "edge_type": "multi_hop",
            "multi_hop_max_dist": 10,
            "num_encoder_layers": 1,
            "embedding_dim": 16,
            "ffn_embedding_dim": 32,
            "num_attention_heads": 2,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
        },
        mixed_precision=False,
        chunk_m=4,
    ).eval()


def _synthetic_shortlist_fixture(seed: int = 2026, n_mols: int = 80, k_per_mol: int = 12):
    rng = np.random.default_rng(seed)
    n_short = n_mols * k_per_mol
    mol_short = np.repeat(np.arange(n_mols, dtype=np.int64), k_per_mol)
    regimes = [scv2.REGIMES[i % len(scv2.REGIMES)] for i in range(n_mols)]
    # Ensure >= 30 mols in pos_mh and neg_mh so context_vp fits distinct regimes cleanly
    for i in range(n_mols):
        if i < 35:
            regimes[i] = "pos_mh"
        elif i < 65:
            regimes[i] = "neg_mh"
        elif i < 72:
            regimes[i] = "pos_na_k"
        elif i < 76:
            regimes[i] = "pos_other"
        else:
            regimes[i] = "neg_other"

    is_ans = np.zeros(n_short, dtype=bool)
    for m in range(n_mols):
        is_ans[m * k_per_mol + int(rng.integers(0, k_per_mol))] = True

    signal = np.where(is_ans, 1.2, 0.0)
    ranker = 0.20 + 0.08 * signal + rng.normal(0.0, 0.07, n_short)
    glacier = 0.30 + 0.15 * signal + rng.normal(0.0, 0.12, n_short)
    flare_v1 = 0.15 + 0.06 * signal + rng.normal(0.0, 0.04, n_short)
    flare_v2 = 0.18 + 0.09 * signal + rng.normal(0.0, 0.05, n_short)
    iceberg = 0.25 + 0.12 * signal + rng.normal(0.0, 0.10, n_short)
    fla = 0.40 * signal + rng.normal(0.0, 0.60, n_short)

    # Make pos_na_k have NaN glacier (mimicking real [M+Na]+/[M+K]+ GLACIER gap!)
    for m, r in enumerate(regimes):
        if r == "pos_na_k":
            glacier[m * k_per_mol : (m + 1) * k_per_mol] = np.nan
    # Individual unsimulable candidate inside a scored molecule
    flare_v1[3] = np.nan
    flare_v2[4] = np.nan

    frozen_pf = rng.normal(-3.0, 1.5, n_short)
    base_spectral = 30.4 * ranker + np.where(np.isfinite(glacier), 17.767 * glacier, 0.0) + fla
    channels = {
        "ranker": ranker,
        "glacier": glacier,
        "flare_v1": flare_v1,
        "flare_v2": flare_v2,
        "iceberg": iceberg,
        "frag_loss_ana": fla,
    }
    return mol_short, n_mols, regimes, is_ans, frozen_pf, base_spectral, channels


# ---------------------------------------------------------------------------------------------------
# 1. Zero-Prior Variance-Locked Spectral Combiner v2
# ---------------------------------------------------------------------------------------------------

def test_combiner_v2_exact_zero_shrinkage_and_mean_preservation(tmp_path: Path):
    mol_short, n_mols, regimes, is_ans, frozen_pf, base_sp, ch = _synthetic_shortlist_fixture()
    tr_mask = np.ones(n_mols, dtype=bool)
    short = np.arange(len(mol_short), dtype=np.int64)
    ch_names = ["ranker", "glacier", "flare_v1", "flare_v2", "frag_loss_ana"]

    for family in ("linear_vp", "context_vp"):
        cfg = scv2.fit_combiner_v2(
            mol_short, n_mols, ch_names, ch, base_sp, frozen_pf, is_ans, regimes, tr_mask,
            family=family, min_regime_mols=20,
            iceberg_backfill_into_glacier=True, iceberg_backfill_scale=1.2,
        )
        out_path = tmp_path / f"combiner_{family}.json"
        sha = scv2.save_config(cfg, out_path)
        loaded, sha2 = scv2.load_config(out_path, expected_sha256=sha)
        assert sha == sha2 and loaded["family"] == family

        new_sp, stats = scv2.apply_combiner(
            loaded, mol_short, short, n_mols, ch, base_sp, regimes,
        )
        std_base = scv2.mean_within_mol_std(base_sp, mol_short, n_mols)
        std_new = scv2.mean_within_mol_std(new_sp, mol_short, n_mols)
        assert abs(std_new - std_base) < 1e-6, f"{family}: std_new={std_new} != std_base={std_base}"
        assert abs(stats["shrinkage_pct"]) < 1e-4

        # Exact shortlist-mean preservation per molecule
        for m in range(n_mols):
            idx = mol_short == m
            assert abs(float(np.mean(new_sp[idx])) - float(np.mean(base_sp[idx]))) < 1e-11

        # Tampered SHA-256 rejected
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            scv2.load_config(out_path, expected_sha256="0" * 64)


def test_combiner_v2_refuses_prior_identity_and_negative_weights():
    mol_short, n_mols, regimes, is_ans, frozen_pf, base_sp, ch = _synthetic_shortlist_fixture(n_mols=12, k_per_mol=6)
    cfg = scv2.fit_combiner_v2(
        mol_short, n_mols, ["ranker", "flare_v1"], ch, base_sp, frozen_pf, is_ans, regimes, np.ones(n_mols, dtype=bool),
    )
    for bad_ch in ("prior", "np_annotated", "pubchem_only", "formula_llr", "pmid_count", "npflag"):
        bad = {**cfg, "channels": ["ranker", bad_ch], "channel_scales": {**cfg["channel_scales"], bad_ch: 1.0}}
        with pytest.raises(ValueError, match="forbids non-spectral"):
            scv2.validate_config(bad)

    neg_w = {**cfg, "global_weights": {"ranker": 1.2, "flare_v1": -0.2}}
    with pytest.raises(ValueError, match="must be >= 0"):
        scv2.validate_config(neg_w)


def test_combiner_v2_missing_channel_nan_routing_and_regime_classifier():
    assert scv2.classify_regime(["[M+H]+"]) == "pos_mh"
    assert scv2.classify_regime(["[M+H]+", "[M-H]-"]) == "pos_mh"
    assert scv2.classify_regime(["[M+Na]+"]) == "pos_na_k"
    assert scv2.classify_regime(["[M+Na]+", "[M+K]+"]) == "pos_na_k"
    assert scv2.classify_regime(["[M+NH4]+"]) == "pos_other"
    assert scv2.classify_regime(["[M-H2O+H]+"]) == "pos_other"
    assert scv2.classify_regime(["[M-H]-"]) == "neg_mh"
    assert scv2.classify_regime(["[M-H]-", "[M+CH2O2-H]-"]) == "neg_mh"
    assert scv2.classify_regime(["[M+CH2O2-H]-"]) == "neg_other"
    assert scv2.classify_regime(["[M+Cl]-"]) == "neg_other"
    assert scv2.classify_regime([]) == "pos_mh"

    # Missing glacier on pos_na_k WITHOUT backfill still produces finite, variance-preserved scores
    mol_short, n_mols, regimes, is_ans, frozen_pf, base_sp, ch = _synthetic_shortlist_fixture(n_mols=20, k_per_mol=10)
    cfg = scv2.fit_combiner_v2(
        mol_short, n_mols, ["ranker", "glacier", "flare_v1"], ch, base_sp, frozen_pf, is_ans, regimes,
        np.ones(n_mols, dtype=bool), iceberg_backfill_into_glacier=False,
    )
    ch_no_g = {**ch, "glacier": np.full_like(ch["glacier"], np.nan)}
    new_sp, stats = scv2.apply_combiner(
        cfg, mol_short, np.arange(len(mol_short), dtype=np.int64), n_mols, ch_no_g, base_sp, regimes,
    )
    assert np.isfinite(new_sp).all()
    assert stats["molecules_missing_channel"] == n_mols


# ---------------------------------------------------------------------------------------------------
# 2. Shipped Wave C1 ens4_AB_ema weight sets & 0.473 backward compatibility
# ---------------------------------------------------------------------------------------------------

def test_shipped_ens4_weight_sets_verbatim_priors():
    base_ref = W.COMBINER["ranker-mean-of-three-sim67timstof-final30b"]
    ext_ref = W.COMBINER["ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"]
    base_e4 = W.COMBINER["ranker-mean-of-four-ens4-ab-ema"]
    ext_e4 = W.COMBINER["ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"]

    for k in ("a", "lambda", "b", "q", "ranker_combine", "pooling"):
        assert base_e4[k] == base_ref[k], f"mismatch on {k}"
    assert base_e4["adduct_weights"] == "formate_equal"
    assert base_e4["ranker_files"] == ["ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "sim67.pt", "final30B.pt"]
    assert base_e4["ranker_sha256"] == scorers.ensemble_sha256(base_e4["ranker_sha256s"])

    for k in ("c", "f", "l", "an", "shortlist", "adduct", "energy_ev", "instrument", "glacier_sha256",
              "eps", "analogue_eps", "power", "centring", "analogue_form", "np_annotated", "np_pubchem_only",
              "np_before_shortlist", "npflag", "npflag_before_shortlist", "npobt", "fragment_water"):
        assert ext_e4[k] == ext_ref[k], f"mismatch on {k}"
    assert ext_e4["extends"] == "ranker-mean-of-four-ens4-ab-ema"

    cfg = combiner.configure(
        "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
        ["m0"], score.Q, log=lambda *a: None,
    )
    assert cfg.ranker["adduct_weights"] == "formate_equal"
    assert len(cfg.ranker["ranker_files"]) == 4
    assert cfg.weights["cosine"] == 30.3994
    assert cfg.weights["glacier"] == 17.767


# ---------------------------------------------------------------------------------------------------
# 3. Multi-FLARE shared-featurization parity (< 1e-6)
# ---------------------------------------------------------------------------------------------------

def test_multi_flare_shared_featurization_exact_parity(tmp_path: Path):
    m1 = _tiny_flare_model(101)
    m2 = _tiny_flare_model(202)
    p1 = tmp_path / "flare_a.pt"
    p2 = tmp_path / "flare_b.pt"
    m1.save(p1, extra={"intensity_transform": "linear"})
    m2.save(p2, extra={"intensity_transform": "linear"})

    smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "not_a_smiles!!!", "CC(=O)Oc1ccccc1C(=O)O", "CCO"]
    mol = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    short = np.arange(5, dtype=np.int64)
    spectra = {
        "mol": np.array([0, 0, 1], dtype=np.int64),
        "adduct": ["[M+H]+", "[M+CH2O2-H]-", "[M+H]+"],
        "off": np.array([0, 3, 6, 9], dtype=np.int64),
        "mz": np.array([93.034, 121.028, 138.031, 91.02, 119.01, 137.02, 110.071, 138.066, 165.077], dtype=np.float64),
        "it": np.array([0.3, 1.0, 0.5, 0.4, 1.0, 0.6, 0.2, 1.0, 0.8], dtype=np.float64),
        "precursor": [181.05, 225.04, 195.088],
        "instrument": ["timsTOF", "timsTOF", "timsTOF"],
        "energies": [[20.0], [35.0], [40.0]],
    }

    r1 = score_shortlist(p1, mol, short, smis, spectra, 2, adduct_weights_table="legacy", device="cpu", threads=2, processes=1, log=lambda *a: None)
    r2 = score_shortlist(p2, mol, short, smis, spectra, 2, adduct_weights_table="formate_equal", device="cpu", threads=2, processes=1, log=lambda *a: None)
    rm = score_shortlist_multi(
        [p1, p2], mol, short, smis, spectra, 2,
        adduct_weights_tables=["legacy", "formate_equal"], device="cpu", threads=2, processes=1, log=lambda *a: None,
    )
    assert len(rm) == 2
    for ref, got in ((r1, rm[0]), (r2, rm[1])):
        assert np.array_equal(ref["simulable"], got["simulable"])
        for col in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
            fin = np.isfinite(ref[col])
            assert np.array_equal(fin, np.isfinite(got[col]))
            assert float(np.max(np.abs(ref[col][fin] - got[col][fin]))) < 1e-6

    # Check blend_two_flare_scores matches manual weighted average
    bl = blend_two_flare_scores(rm[0]["flare_score"], rm[1]["flare_score"], weight_v2=0.6, scale_v2=1.15)
    manual = 0.4 * r1["flare_score"] + 0.6 * 1.15 * r2["flare_score"]
    fin = np.isfinite(manual)
    assert float(np.max(np.abs(bl[fin] - manual[fin]))) < 1e-12
    assert np.isnan(bl[2])  # unsimulable SMILES stays NaN


# ---------------------------------------------------------------------------------------------------
# 4. APRIOR features, determinism, XGBoost -> NumPy/Numba parity, centering & 120-row smoke train
# ---------------------------------------------------------------------------------------------------

def test_aprior_features_determinism_and_chemistry():
    smis = [
        "CC(=O)O",                     # acetic acid (carboxylic acid)
        "CCN(CC)CC",                   # triethylamine (basic amine)
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose (aliphatic OH + cyclic O)
        "Oc1ccccc1",                   # phenol (phenol OH)
        "invalid_smiles$$$",           # unparseable
    ]
    x1, ok1 = featurize_smiles_batch(smis, processes=1)
    x2, ok2 = featurize_smiles_batch(smis, processes=1)
    assert x1.shape == (5, N_FEATURES) and x1.dtype == np.float32
    assert np.array_equal(ok1, np.array([True, True, True, True, False]))
    assert np.array_equal(x1, x2) and np.array_equal(ok1, ok2)
    assert np.isfinite(x1).all()

    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    assert x1[0, idx["sm_carboxylic_acid"]] == 1.0
    assert x1[1, idx["sm_basic_amine"]] == 1.0
    assert x1[2, idx["sm_aliphatic_oh"]] >= 4.0 and x1[2, idx["sm_cyclic_o"]] == 1.0
    assert x1[3, idx["sm_phenol_oh"]] == 1.0
    assert featurize_smiles_one("not_valid") is None


def test_aprior_train_export_parity_and_shortlist_centering(tmp_path: Path):
    from pipeline.results.combiner_v2.scripts.train_aprior import train_aprior

    # Build tiny 120-molecule synthetic multi-fold dataset with real chemically diverse SMILES
    base_smis = [
        ("CC(=O)O", 0, 1), ("CCC(=O)O", 0, 1), ("CCCC(=O)O", 0, 1), ("c1ccccc1C(=O)O", 0, 1),
        ("Oc1ccccc1", 0, 1), ("Cc1ccc(O)cc1", 0, 1), ("O=C(O)c1ccc(O)cc1", 0, 1), ("CC(=O)Oc1ccccc1C(=O)O", 0, 1),
        ("CCN(CC)CC", 1, 0), ("CCCN(CC)CC", 1, 0), ("c1ccncc1", 1, 0), ("Cc1ccncc1", 1, 0),
        ("CN1CCCC1", 1, 0), ("CCN1CCCCC1", 1, 0), ("NCc1ccccc1", 1, 0), ("CN(C)c1ccccc1", 1, 0),
        ("OCC(O)CO", 1, 1), ("OCC(O)C(O)CO", 1, 1), ("COCCOCCOC", 1, 0), ("CC(=O)OCC", 1, 0),
    ]
    rows = []
    rng = np.random.default_rng(42)
    for i in range(120):
        smi, y_mh, y_neg = base_smis[i % len(base_smis)]
        rows.append({
            "inchikey14": f"SYNTHIK{i:07d}",
            "molecule_key": f"SYNTHIK{i:07d}",
            "smiles": smi,
            "cv_fold": i % 5,
            "is_e180_only": bool(i % 4 == 0),
            "n_spectra": 2,
            "n_libs": 1,
            "has_pos": True,
            "has_neg": True,
            "has_dual_lib": True,
            "has_pub_dual_lib": not bool(i % 4 == 0),
            "y_pos_mh": int(y_mh),
            "y_pos_na_k": int(rng.integers(0, 2)),
            "y_pos_nh4": int(rng.integers(0, 2)),
            "y_pos_h2o": int(rng.integers(0, 2)),
            "y_neg_mh": int(y_neg),
            "y_neg_formate": int(rng.integers(0, 2)),
            "y_neg_cl": int(rng.integers(0, 2)),
        })
    data_pq = tmp_path / "synth_aprior.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), data_pq)

    out_dir = tmp_path / "aprior_out"
    man = train_aprior(
        data_pq, out_dir,
        n_estimators=12, max_depth=3, early_stopping_rounds=5,
        processes=1, threads=2,
    )
    model_path = Path(man["model_path"])
    assert model_path.is_file()
    for cls, diffs in man["parity_max_abs_margin_diff"].items():
        assert diffs["xgb_vs_numpy"] < 1e-5, f"{cls} numpy parity failed: {diffs}"
        assert diffs["xgb_vs_numba"] < 1e-5, f"{cls} numba parity failed: {diffs}"

    # Verify shortlist scoring: exact mean 0.0 per molecule, neutral 0.0 for bad SMILES & unmapped adducts
    mod = ApriorGBDTModel.load(model_path, expected_sha256=man["model_sha256"])
    mol = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    short = np.arange(9, dtype=np.int64)
    smis_sl = ["CC(=O)O", "CCN(CC)CC", "OCC(O)CO", "bad_smiles!!!", "c1ccncc1", "Oc1ccccc1", "COCCOCCOC", "CC(=O)O", "c1ccncc1"]
    spectra = {
        "mol": np.array([0, 0, 1, 2], dtype=np.int64),
        "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-", "[M]+"],  # mol 2 has unmapped adduct [M]+ -> neutral 0.0
    }
    res = score_aprior_shortlist(mod, mol, short, smis_sl, spectra, 3, processes=1, log=lambda *a: None)
    ap_c = res["aprior_centered"]
    assert np.isfinite(ap_c).all()
    assert abs(float(np.mean(ap_c[0:4]))) < 1e-12
    assert ap_c[3] == 0.0  # unparseable SMILES is neutral 0.0
    assert abs(float(np.mean(ap_c[4:7]))) < 1e-12
    assert np.all(ap_c[7:9] == 0.0)  # unmapped adduct molecule gets exact 0.0


def test_prepared_aprior_zero_leakage_audit_if_built():
    audit_p = ROOT / "build" / "combiner_v2" / "aprior_data" / "external_zero_leakage_audit.json"
    if not audit_p.is_file():
        pytest.skip("prepare_aprior.py --audit-external not yet run in this checkout")
    rep = json.loads(audit_p.read_text())
    assert rep["status"] == "PASS"
    assert rep["unparseable_smiles"] == 0
    assert rep["cross_fold_stored_ik14_overlap"] == 0
    assert rep["cross_fold_rdkit_ik14_overlap"] == 0
    for src, chk in rep["checks"].items():
        assert chk["full"] == 0 and chk["key14"] == 0 and chk["stored_ik14"] == 0 and chk["rdkit_ik14"] == 0, f"leak on {src}: {chk}"


# ---------------------------------------------------------------------------------------------------
# 5. End-to-end stage.run with combiner_v2 + APRIOR + 0.473 backward compatibility
# ---------------------------------------------------------------------------------------------------

def test_stage_run_backward_compat_and_combiner_v2_frozen_priors(tmp_path: Path):
    # Minimal valid candidates/v1 + spectra/v1 + cosine cache + combiner_v2 + APRIOR
    from pipeline.formula_rank.stage import sha256 as _sha256

    spec_p = tmp_path / "spectra.parquet"
    sp_tbl = pa.table({
        "molecule_id": ["m0", "m1"],
        "adduct": ["[M+H]+", "[M-H]-"],
        "precursor_mz": [181.05, 137.024],
        "ms2_mzs": [[93.034, 121.028], [93.034, 109.029]],
        "ms2_normalized_intensities": [[0.4, 1.0], [0.5, 1.0]],
        "instrument_type": ["timsTOF", "timsTOF"],
        "collision_energy_ev": [[35.0], [35.0]],
    })
    pq.write_table(sp_tbl, spec_p)
    spec_sha = _sha256(spec_p)

    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    c_df = pd.DataFrame({
        "molecule_id": ["m0", "m0", "m0", "m1", "m1", "m1"],
        "formula_key": np.array([10, 10, 10, 20, 20, 20], dtype=np.uint64),
        "formula_rank": np.array([1, 1, 1, 1, 1, 1], dtype=np.int32),
        "formula_llr": np.array([2.0, 2.0, 2.0, 1.5, 1.5, 1.5], dtype=np.float64),
        "key": ["K0A", "K0B", "K0C", "K1A", "K1B", "K1C"],
        "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC", "OCC(O)CO", "Oc1ccccc1", "c1ccncc1", "CC(=O)O"],
        "pmid_count": np.array([5, 1, 0, 3, 2, 0], dtype=np.int64),
        "patent_count": np.array([1, 0, 0, 0, 1, 0], dtype=np.int64),
        "n_taxa": np.array([2, 0, 0, 1, 0, 0], dtype=np.int64),
        **{f: np.array([True, True, False, True, False, True]) for f in score.ANNOTATION_FLAGS},
    })
    pq.write_table(pa.Table.from_pandas(c_df, preserve_index=False), cand_dir / "candidates.parquet")
    pq.write_table(pa.table({"molecule_id": ["m0", "m1"], "status": ["ok", "ok"]}), cand_dir / "molecules.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 100},
        "input": {"spectra": str(spec_p), "spectra_sha256": spec_sha},
    }))

    # Legacy formula-only run vs default flags omitted -> bit-for-bit identical
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    stage.run(cand_dir, spec_p, out_a, reference=None, weights="formula-only", log=lambda *a: None)
    stage.run(cand_dir, spec_p, out_b, reference=None, weights="formula-only", log=lambda *a: None)
    ta = pq.read_table(out_a / "ranked.parquet").to_pandas()
    tb = pq.read_table(out_b / "ranked.parquet").to_pandas()
    pd.testing.assert_frame_equal(ta, tb)

    # Full Wave D stage.run with precomputed ranker cosines + multi-FLARE + combiner_v2 + APRIOR
    r_sha = W.COMBINER["ranker"]["ranker_sha256"]
    cos_dir = tmp_path / "cos_cache"
    cos_dir.mkdir()
    cos_vals = np.array([0.3, 0.5, 0.2, 0.4, 0.6, 0.1], dtype=np.float32)
    np.save(cos_dir / "pair_cosine.npy", cos_vals)
    np.save(cos_dir / "cosine.npy", cos_vals.astype(np.float64))
    np.save(cos_dir / "blind.npy", np.zeros(6, dtype=np.float32))
    np.save(cos_dir / "row_mol.npy", np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    np.save(cos_dir / "query_vectors.npy", np.ones((2, 8), dtype=np.float32))
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1"],
            "mol": [0, 1],
            "adduct": ["[M+H]+", "[M-H]-"],
            "n_peaks": [2, 2],
            "precursor_mz": [181.05, 137.024],
        }),
        cos_dir / "spectra.parquet",
    )
    (cos_dir / "record.json").write_text(json.dumps({
        "contract": "cosines/v1",
        "ranker": {"sha256": r_sha, "run": "mock"},
        "candidates": {
            "path": str(cand_dir),
            "sha256": _sha256(cand_dir / "candidates.parquet"),
            "rows": 6,
            "molecules": 2,
        },
        "spectra": {
            "path": str(spec_p),
            "sha256": spec_sha,
            "counts": {"rows": 2},
        },
        "counts": {"pairs": 6},
    }))

    # Create tiny FLARE v1 & v2 checkpoints + combiner_v2.json + minimal APRIOR model
    fl1_p, fl2_p = tmp_path / "fl1.pt", tmp_path / "fl2.pt"
    _tiny_flare_model(11).save(fl1_p, extra={"intensity_transform": "linear"})
    _tiny_flare_model(22).save(fl2_p, extra={"intensity_transform": "linear"})

    comb_p = tmp_path / "combiner_v2.json"
    scv2.save_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "flare_v1", "flare_v2", "frag_loss_ana"],
        "channel_scales": {"ranker": 0.15, "flare_v1": 0.10, "flare_v2": 0.10, "frag_loss_ana": 1.0},
        "target_spectral_std": 2.5,
        "global_weights": {"ranker": 0.35, "flare_v1": 0.25, "flare_v2": 0.30, "frag_loss_ana": 0.10},
        "global_renorm": 3.0,
        "aprior_weight": 0.25,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": "legacy",
        "flare_v2_adduct_weights": "legacy",
    }, comb_p)

    # Minimal 1-tree pure JSON APRIOR model (zero xgboost needed!)
    ap_p = tmp_path / "aprior.json.gz"
    ap_mod = ApriorGBDTModel({
        "format_version": "aprior_gbdt/v1",
        "adduct_classes": ["pos_mh", "neg_mh"],
        "feature_names": list(FEATURE_NAMES),
        "heads": {
            "pos_mh": {"base_margin": 0.0, "temperature": 1.0, "bias": 0.0, "trees": [{"feat": [0, -1, -1], "thresh": [120.0, 0.0, 0.0], "yes": [1, 0, 0], "no": [2, 0, 0], "missing": [1, 0, 0], "leaf": [0.0, 0.5, -0.5]}]},
            "neg_mh": {"base_margin": 0.0, "temperature": 1.0, "bias": 0.0, "trees": [{"feat": [0, -1, -1], "thresh": [120.0, 0.0, 0.0], "yes": [1, 0, 0], "no": [2, 0, 0], "missing": [1, 0, 0], "leaf": [0.0, -0.4, 0.4]}]},
        },
    })
    ap_sha = ap_mod.save(ap_p)

    out_base = tmp_path / "out_ranker_frag"
    out_wd = tmp_path / "out_wave_d"
    stage.run(cand_dir, spec_p, out_base, reference=None, weights="ranker-fragments", cosines=cos_dir, processes=1, threads=1, log=lambda *a: None)
    rec_wd = stage.run(
        cand_dir, spec_p, out_wd, reference=None, weights="ranker-fragments", cosines=cos_dir,
        flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p,
        spectral_combiner_v2=comb_p, aprior_model=ap_p,
        processes=1, threads=1, log=lambda *a: None,
    )
    r_base = pq.read_table(out_base / "ranked.parquet").to_pandas().set_index(["molecule_id", "key"])
    r_wd = pq.read_table(out_wd / "ranked.parquet").to_pandas().set_index(["molecule_id", "key"]).reindex(r_base.index)
    # Prior & formula MUST stay 100% frozen & bit-for-bit identical!
    np.testing.assert_allclose(r_wd["prior"].to_numpy(), r_base["prior"].to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(r_wd["formula"].to_numpy(), r_base["formula"].to_numpy(), rtol=0, atol=0)
    assert rec_wd["config"]["spectral_combiner_v2"]["family"] == "linear_vp"
    assert rec_wd["config"]["aprior"]["model_sha256"] == ap_sha
    assert rec_wd["config"]["flare"]["routed_to_combiner_v2"] is True

    # Fail-fast when combiner_v2 specifies aprior_weight > 0 but --aprior-model is omitted
    with pytest.raises(ValueError, match="--aprior-model was not provided"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_fail", reference=None, weights="ranker-fragments", cosines=cos_dir,
            spectral_combiner_v2=comb_p, processes=1, threads=1, log=lambda *a: None,
        )


# ---------------------------------------------------------------------------------------------------
# 6. Strict CASMI lock in fit_eval_combiner_v2.py
# ---------------------------------------------------------------------------------------------------

def test_fit_eval_combiner_v2_strict_casmi_lock(tmp_path: Path):
    from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as FCV

    with pytest.raises(SystemExit, match="STRICT CASMI LOCK"):
        FCV.assert_casmi_lock(["casmi2022_transfer"], allow_external=False)
    with pytest.raises(SystemExit, match="STRICT CASMI LOCK"):
        FCV.assert_casmi_lock(["casmi2017"], allow_external=False)

    # Refuses external without --external flag
    import argparse
    with pytest.raises(SystemExit, match="--external is required"):
        FCV.run_external_locked(argparse.Namespace(external=False, dev_locked=str(tmp_path / "missing.json")))

    # Refuses external with missing dev_locked.json
    with pytest.raises(SystemExit, match="missing dev_locked.json"):
        FCV.verify_dev_locked_for_external(tmp_path / "missing.json")

    # Refuses tampered combiner_v2 SHA-256
    comb_p = tmp_path / "c.json"
    scv2.save_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.1},
        "target_spectral_std": 1.0,
        "global_weights": {"ranker": 1.0},
        "global_renorm": 1.0,
    }, comb_p)
    bad_lock = tmp_path / "dev_locked.json"
    bad_lock.write_text(json.dumps({
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "combiner_v2_path": str(comb_p),
        "combiner_v2_sha256": "f" * 64,
    }))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        FCV.verify_dev_locked_for_external(bad_lock)


# ---------------------------------------------------------------------------------------------------
# 7. kaggle_upload.py prepare, notebook patching & code.zip isolation (0 pipeline.results imports!)
# ---------------------------------------------------------------------------------------------------

def _import_kaggle_upload():
    spec = importlib.util.spec_from_file_location("kaggle_upload_wd", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_kaggle_code_zip_zero_results_imports_and_wave_d_patching(tmp_path: Path, monkeypatch):
    K = _import_kaggle_upload()
    monkeypatch.setattr(K, "CODE", tmp_path / "code")
    code_out = K.code_dir()
    zpath = code_out / "code.zip"
    assert zpath.is_file()

    prod_prefixes = (
        "clean/",
        "pipeline/aprior/",
        "pipeline/flare/",
        "pipeline/formula/",
        "pipeline/formula_rank/",
        "pipeline/formula_to_isomer/",
        "pipeline/glacier/",
        "pipeline/iceberg/",
        "pipeline/isomer_rank/",
        "pipeline/spectra/",
        "pipeline/run.py",
        "pipeline/submission.py",
        "pipeline/paths.py",
    )
    forbidden_prefixes = ("pipeline.results", "legacy_pipeline", "legacy-pipeline")
    bundled_py: list[str] = []
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "pipeline/isomer_rank/spectral_combiner_v2.py" in names
        assert "pipeline/aprior/__init__.py" in names
        assert "pipeline/aprior/features.py" in names
        assert "pipeline/aprior/model.py" in names
        assert "pipeline/aprior/scorer.py" in names
        assert "pipeline/isomer_rank/weight_sets/ranker-mean-of-four-ens4-ab-ema.json" in names
        assert "pipeline/isomer_rank/weight_sets/ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable.json" in names
        for fname in sorted(names):
            assert not fname.startswith("pipeline/results/")
            if not fname.endswith(".py") or not fname.startswith(prod_prefixes):
                continue
            bundled_py.append(fname)
            tree = ast.parse(zf.read(fname).decode("utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden_prefixes), f"{fname} imports forbidden {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(forbidden_prefixes), f"{fname} imports forbidden {node.module}"
    # Also scan pipeline/deploy/*.py directly for zero pipeline.results / legacy-pipeline imports
    for dep_f in sorted((ROOT / "pipeline" / "deploy").glob("*.py")):
        tree = ast.parse(dep_f.read_text(encoding="utf-8"), filename=str(dep_f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f"{dep_f.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), f"{dep_f.name} imports forbidden {node.module}"
    assert len(bundled_py) > 20

    # Verify 0.473 notebook_source untouched when Wave D flags are omitted, and Wave D flags patch cleanly
    src_0473 = K.notebook_source(
        "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable",
        stack_options={"flare": "flare.pt", "library_mode": "fragment_max", "library_metric": "entropy"},
    )
    assert "FLARE = 'flare.pt'" in src_0473
    assert "FLARE_V2 = None" in src_0473
    assert "SPECTRAL_COMBINER_V2 = None" in src_0473
    assert "APRIOR_MODEL = None" in src_0473

    src_wd = K.notebook_source(
        "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
        stack_options={
            "flare": "flare.pt",
            "flare_v2": "flare_v2.pt",
            "flare_adduct_weights": "legacy",
            "flare_v2_adduct_weights": "formate_equal",
            "spectral_combiner_v2": "combiner_v2.json",
            "aprior_model": "aprior_model.json.gz",
            "aprior_weight": 0.5,
            "iceberg": "iceberg.pt",
            "iceberg_mode": "backfill",
        },
    )
    assert "FLARE_V2 = 'flare_v2.pt'" in src_wd
    assert "SPECTRAL_COMBINER_V2 = 'combiner_v2.json'" in src_wd
    assert "APRIOR_MODEL = 'aprior_model.json.gz'" in src_wd
    assert "APRIOR_WEIGHT = 0.5" in src_wd

    # Verify ranker_dir bundles Wave D files cleanly (using tiny mock files)
    mock_rdir = tmp_path / "ranker_in"
    mock_rdir.mkdir()
    mock_wheels = tmp_path / "wheels"
    mock_wheels.mkdir()
    for py in K.RDKIT_PYTHONS:
        tag = f"cp{py.replace('.', '')}"
        (mock_wheels / f"rdkit-{K.RDKIT_VERSION}-{tag}-{tag}-manylinux_2_28_x86_64.whl").write_bytes(b"whl")
    ckpt_name = K.checkpoint_name()
    (mock_rdir / ckpt_name).write_bytes(b"ckpt0")
    h0 = K.sha256(mock_rdir / ckpt_name)
    (mock_rdir / K.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": h0}}))
    mock_glac = tmp_path / "glacier_msg.ckpt"
    mock_glac.write_bytes(b"glac")

    fl1_f = tmp_path / "f1.pt"
    fl2_f = tmp_path / "f2.pt"
    cv2_f = tmp_path / "cv2.json"
    ap_f = tmp_path / "ap.json.gz"
    for p, b in ((fl1_f, b"f1"), (fl2_f, b"f2"), (cv2_f, b"{}"), (ap_f, b"ap")):
        p.write_bytes(b)

    monkeypatch.setattr(K, "RANKER", mock_rdir)
    monkeypatch.setattr(K, "WHEELS", mock_wheels)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "ranker_out")
    monkeypatch.setattr(K, "glacier_files", lambda: {"glacier_msg.ckpt": mock_glac})

    r_out = K.ranker_dir(
        weights="ranker",
        flare_file=fl1_f,
        flare_v2_file=fl2_f,
        spectral_combiner_v2_file=cv2_f,
        aprior_model_file=ap_f,
    )
    manifest = json.loads((r_out / "ranker_manifest.json").read_text())
    for expected in ("flare.pt", "flare_v2.pt", "combiner_v2.json", "aprior_model.json.gz"):
        assert expected in manifest["files"] and (r_out / expected).is_file()


# ---------------------------------------------------------------------------------------------------
# 8. Targeted Regression Tests for Pre-Training Review Findings (C1-C4, H1-H3, M1-M4, L1-L4)
# ---------------------------------------------------------------------------------------------------

def test_c1_m1_routed_cosines_spectrum_count_weighted_parity(tmp_path: Path):
    """[C1, M1] Verify simulated.routed_cosines and spectrum-count-weighted dual-mode routing match to < 1e-12."""
    from pipeline.isomer_rank import simulated

    # Mol 0 has 3 pos spectra + 1 neg spectrum (asymmetric 3:1 count -> naive 0.5/0.5 average is WRONG!)
    # Mol 1 has 1 pos spectrum + 2 neg spectra (asymmetric 1:2 count)
    spec_p = tmp_path / "asym_spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m0", "m0", "m0", "m1", "m1", "m1"],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+", "[M-H]-", "[M+CH2O2-H]-"],
            "precursor_mz": [200.1, 200.1, 200.1, 198.08, 180.1, 178.08, 224.09],
            "ms2_mzs": [
                [80.05, 120.06], [80.05, 140.07], [100.05, 160.08], [75.04, 115.05],
                [90.05, 130.06], [85.04, 125.05], [85.04, 145.06],
            ],
            "ms2_normalized_intensities": [
                [0.4, 1.0], [0.8, 1.0], [0.3, 1.0], [0.6, 1.0],
                [0.5, 1.0], [0.9, 1.0], [0.7, 1.0],
            ],
            "collision_energy_ev": [[20.0], [40.0], [60.0], [35.0], [35.0], [35.0], [35.0]],
        }),
        spec_p,
    )
    mols = ["m0", "m1"]
    q_routed, _ = simulated.query_spectra_routed(
        spec_p, mols, null_policy="merge204060", merge_mode="bpi",
        energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
    )
    smis = np.array(["CCO", "CCC", "CCO", "CCC"], dtype=object)
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    pos_sims = {
        20.0: {"CCO": (np.array([80.05, 120.06]), np.array([0.4, 1.0])), "CCC": (np.array([80.05]), np.array([1.0]))},
        35.0: {"CCO": (np.array([90.05, 130.06]), np.array([0.5, 1.0])), "CCC": (np.array([130.06]), np.array([1.0]))},
        40.0: {"CCO": (np.array([80.05, 140.07]), np.array([0.8, 1.0])), "CCC": (np.array([140.07]), np.array([1.0]))},
        60.0: {"CCO": (np.array([100.05, 160.08]), np.array([0.2, 1.0])), "CCC": (np.array([100.05]), np.array([1.0]))},
    }
    neg_sims_by_k = {
        ("[M-H]-", 35.0, "timsTOF"): {
            "CCO": (np.array([75.04, 85.04, 125.05]), np.array([0.2, 0.3, 1.0])),
            "CCC": (np.array([75.04, 115.05]), np.array([0.6, 1.0])),
        },
        ("[M+CH2O2-H]-", 35.0, "timsTOF"): {
            "CCO": (np.array([85.04]), np.array([1.0])),
            "CCC": (np.array([85.04, 145.06]), np.array([0.7, 1.0])),
        },
    }
    q_pos = {m: [e for e in es if e[4] != "N"] for m, es in q_routed.items()}
    q_neg = {m: [e for e in es if e[4] == "N"] for m, es in q_routed.items()}
    g_all = simulated.routed_cosines(mol_arr, smis, q_routed, pos_sims, {}, neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=1)
    g_pos = simulated.routed_cosines(mol_arr, smis, q_pos, pos_sims, {}, metric="hybrid", entropy_weight=0.5, processes=1)
    g_neg = simulated.routed_cosines(mol_arr, smis, q_neg, {}, {}, neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=1)

    n_p = np.array([3.0, 3.0, 1.0, 1.0])
    n_n = np.array([1.0, 1.0, 2.0, 2.0])
    wt = (n_p * g_pos + n_n * g_neg) / (n_p + n_n)
    naive = 0.5 * (g_pos + g_neg)
    assert float(np.max(np.abs(g_all - wt))) < 1e-12
    assert float(np.max(np.abs(g_all - naive))) > 0.02  # confirms asymmetric counts truly differ from naive 0.5/0.5!


def test_c2_iceberg_checkpoint_parity_verifier(tmp_path: Path):
    """[C2] Verify fail-fast ICEBERG checkpoint weight-parity checker passes on bit-identical weights and fails on perturbation."""
    from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as FCV

    w_gen = {"lin.weight": torch.tensor([[1.0, -2.0], [3.5, 0.25]], dtype=torch.float32)}
    w_int = {"out.bias": torch.tensor([0.1, 0.2], dtype=torch.float32)}
    p_src = tmp_path / "contr_best.pt"
    p_inst = tmp_path / "inten_best.pt"
    p_bad = tmp_path / "perturbed.pt"

    torch.save({"gen_config": {"d": 8}, "inten_config": {"d": 8}, "gen_state_dict": w_gen, "inten_state_dict": w_int, "extra": {"stage": "contr"}}, p_src)
    torch.save({"gen_config": {"d": 8}, "inten_config": {"d": 8}, "gen_state_dict": w_gen, "inten_state_dict": w_int, "extra": {"stage": "inten"}}, p_inst)
    w_bad = {"lin.weight": w_gen["lin.weight"] + 1e-6}
    torch.save({"gen_config": {"d": 8}, "inten_config": {"d": 8}, "gen_state_dict": w_bad, "inten_state_dict": w_int, "extra": {"stage": "inten"}}, p_bad)

    # Identical file passes via exact SHA-256 fast-path
    res_same = FCV.verify_iceberg_checkpoint_parity(p_src, p_src)
    assert res_same["exact_file_sha256_match"] is True and res_same["weight_parity_max_abs_diff"] == 0.0

    # Different metadata but bit-identical weights passes with max_abs_diff == 0.0
    res_meta = FCV.verify_iceberg_checkpoint_parity(p_src, p_inst)
    assert res_meta["exact_file_sha256_match"] is False and res_meta["weight_parity_max_abs_diff"] == 0.0 and res_meta["n_tensors_checked"] == 2

    # Perturbed tensor MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="weight mismatch"):
        FCV.verify_iceberg_checkpoint_parity(p_src, p_bad)

    # Live installed checkpoint check when present on disk
    if FCV.ICEBERG_INTEN_SRC_CKPT.is_file() and FCV.CKPT_ICEBERG_INTEN.is_file():
        live_ib = FCV.verify_iceberg_checkpoint_parity(FCV.ICEBERG_INTEN_SRC_CKPT, FCV.CKPT_ICEBERG_INTEN)
        assert live_ib["weight_parity_max_abs_diff"] == 0.0
    if FCV.ICEBERG_CONTR_SRC_CKPT.is_file() and FCV.CKPT_ICEBERG_CONTR.is_file():
        live_cl = FCV.verify_iceberg_checkpoint_parity(FCV.ICEBERG_CONTR_SRC_CKPT, FCV.CKPT_ICEBERG_CONTR)
        assert live_cl["weight_parity_max_abs_diff"] == 0.0


def test_c3_external_glacier_dispatch_v1_v2_and_mixed(tmp_path: Path):
    """[C3] Verify _compute_external_glacier_scores dispatches cleanly across v1, v2, and mixed (ZERO CASMI reads!)."""
    from pipeline.glacier._chem import normalize_smiles
    from pipeline.isomer_rank import simulated
    from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as FCV

    spec_p = tmp_path / "ext_synth_spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m0", "m0"],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "precursor_mz": [200.1, 200.1, 198.08],
            "ms2_mzs": [[80.05, 120.06], [80.05, 120.06], [75.04, 115.05]],
            "ms2_normalized_intensities": [[0.5, 1.0], [0.5, 1.0], [0.6, 1.0]],
            "collision_energy_ev": [[35.0], [35.0], [35.0]],
        }),
        spec_p,
    )
    pos_store = tmp_path / "pos_v2_store"
    neg_store = tmp_path / "neg_v2_store"
    pos_sha, neg_sha = "a" * 64, "b" * 64
    smis = ["CCO", "CCC"]
    simulated.append_to_store(
        pos_store,
        [("CCO", "CCO", np.array([80.05, 120.06]), np.array([0.5, 1.0]), 2, ""),
         ("CCC", "CCC", np.array([80.05]), np.array([1.0]), 1, "")],
        glacier_sha256=pos_sha, adduct="[M+H]+", energy=35.0, instrument="timsTOF",
    )
    simulated.append_to_store(
        neg_store,
        [("CCO", "CCO", np.array([75.04, 115.05]), np.array([0.6, 1.0]), 2, ""),
         ("CCC", "CCC", np.array([75.04]), np.array([1.0]), 1, "")],
        glacier_sha256=neg_sha, adduct="[M-H]-", energy=35.0, instrument="timsTOF",
    )
    # v1 neg_master deliberately gives different spectra from neg_v2_store so mixed != v2!
    neg_master = {
        (normalize_smiles("CCO"), "[M-H]-", 35.0, "timsTOF"): (np.array([75.04]), np.array([1.0])),
        (normalize_smiles("CCC"), "[M-H]-", 35.0, "timsTOF"): (np.array([75.04, 115.05]), np.array([0.6, 1.0])),
    }
    g_v1 = np.array([0.11, 0.22], dtype=np.float64)
    mol_arr = np.array([0, 0], dtype=np.int64)
    in_sl = np.array([True, True], dtype=bool)
    smis_arr = np.array(smis, dtype=object)

    out_v1 = FCV._compute_external_glacier_scores("glacier_v1_hybrid", g_v1, spec_p, ["m0"], mol_arr, in_sl, smis_arr, neg_master, pos_sha, neg_sha, pos_store=pos_store, neg_store=neg_store, processes=1)
    out_v2 = FCV._compute_external_glacier_scores("glacier_v2_hybrid", g_v1, spec_p, ["m0"], mol_arr, in_sl, smis_arr, neg_master, pos_sha, neg_sha, pos_store=pos_store, neg_store=neg_store, processes=1)
    out_mix = FCV._compute_external_glacier_scores("glacier_mixed_hybrid", g_v1, spec_p, ["m0"], mol_arr, in_sl, smis_arr, neg_master, pos_sha, neg_sha, pos_store=pos_store, neg_store=neg_store, processes=1)

    np.testing.assert_array_equal(out_v1, g_v1)
    assert np.isfinite(out_v2).all() and np.isfinite(out_mix).all()
    assert out_v2[0] > 0.99  # exact match on BOTH pos v2 + neg v2
    assert out_mix[0] < out_v2[0] and out_mix[1] > out_v2[1]  # v1 neg_master swaps who matches neg!

    # Fail-fast on missing simulable SMILES in v2 store
    with pytest.raises(AssertionError, match="missing 1 simulable SMILES"):
        FCV._compute_external_glacier_scores(
            "glacier_v2_hybrid", np.array([0.1, 0.2, 0.3]), spec_p, ["m0"],
            np.array([0, 0, 0], dtype=np.int64), np.array([True, True, True]),
            np.array(["CCO", "CCC", "CCCC"], dtype=object), neg_master, pos_sha, neg_sha,
            pos_store=pos_store, neg_store=neg_store, processes=1,
        )


def test_c4_l1_flare_adduct_weights_and_mode_strict_alignment():
    """[C4, L1] validate_config requires explicit FLARE adduct weights & mode whenever FLARE channels are present."""
    base_cfg = {
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "flare_v1", "flare_v2"],
        "channel_scales": {"ranker": 0.1, "flare_v1": 0.1, "flare_v2": 0.1},
        "target_spectral_std": 2.0,
        "global_weights": {"ranker": 0.4, "flare_v1": 0.3, "flare_v2": 0.3},
        "global_renorm": 2.0,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": "legacy",
        "flare_v2_adduct_weights": "formate_equal",
    }
    valid = scv2.validate_config(base_cfg)
    assert valid["flare_v1_adduct_weights"] == "legacy"
    assert valid["flare_v2_adduct_weights"] == "formate_equal"
    assert valid["flare_mode"] == "combined"

    with pytest.raises(ValueError, match="flare_v1_adduct_weights"):
        scv2.validate_config({**base_cfg, "flare_v1_adduct_weights": None})
    with pytest.raises(ValueError, match="flare_v2_adduct_weights"):
        scv2.validate_config({**base_cfg, "flare_v2_adduct_weights": None})
    with pytest.raises(ValueError, match="flare_mode"):
        scv2.validate_config({**base_cfg, "flare_mode": None})
    with pytest.raises(ValueError, match="flare_v2_adduct_weights"):
        scv2.validate_config({**base_cfg, "flare_v2_adduct_weights": "bad_preset"})


def test_h1_aprior_ablation_never_mutates_baseline():
    """[H1] Verify select_aprior_weight compares EVERY w_ap against the FROZEN w=0.0 baseline."""
    from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as FCV

    base_ev = {"score": 0.500}
    base_cfg = {"aprior_weight": 0.0}
    # Gains vs w=0.0: w=0.25 -> +0.0020, w=0.50 -> +0.0030, w=1.0 -> +0.0015
    # Under the old baseline-mutation bug, w=0.50 would be compared to w=0.25 (+0.0010 < 0.0020) and skipped!
    gain_map = {0.25: 0.0020, 0.50: 0.0030, 1.0: 0.0015}
    seen_bases: list[float] = []

    def _eval(w: float):
        return {"score": 0.500 + gain_map[w]}, {"aprior_weight": w}, {"w": w}

    def _cmp(ev_b, ev_c):
        seen_bases.append(ev_b["score"])
        d = ev_c["score"] - ev_b["score"]
        return {
            "np_folds_0_4_only": {"diff": d},
            "adduct_non_mh": {"diff": d},
            "adduct_[M+H]+": {"diff": 0.0},
            "dev_pubchem_only": {"diff": 0.0},
        }

    best_cfg, best_ev, best_w, abl = FCV.select_aprior_weight(base_cfg, base_ev, (0.25, 0.50, 1.0), _eval, _cmp)
    assert seen_bases == [0.500, 0.500, 0.500]  # baseline NEVER mutated!
    assert best_w == 0.50 and best_cfg["aprior_weight"] == 0.50 and abs(best_ev["score"] - 0.503) < 1e-12
    assert abs(abl["w_0.50"]["vs_winner"]["np_folds_0_4_only"]["diff"] - 0.0030) < 1e-12


def test_h2_m3_l1_l2_stage_vs_eval_harness_end_to_end_parity_and_guards(tmp_path: Path):
    """[H2, M3, L1, L2] Real end-to-end parity between fit_eval_combiner_v2's formula and stage.run()
    across BOTH shortlisted AND non-shortlisted rows (< 1e-6, identical ranks!), plus M3/L1/L2 fail-fast guards."""
    from pipeline.formula_rank.stage import sha256 as _sha256
    from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as FCV

    # 3 molecules x 30 candidates each, shortlist_size=25 -> 25 shortlisted + 5 non-shortlisted per molecule!
    spec_p = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1", "m2"],
            "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"],
            "precursor_mz": [181.05, 137.024, 203.032],
            "ms2_mzs": [[93.034, 121.028], [93.034, 109.029], [93.034, 135.04]],
            "ms2_normalized_intensities": [[0.4, 1.0], [0.5, 1.0], [0.6, 1.0]],
            "instrument_type": ["timsTOF", "timsTOF", "timsTOF"],
            "collision_energy_ev": [[35.0], [35.0], [35.0]],
        }),
        spec_p,
    )
    spec_sha = _sha256(spec_p)

    base_smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC", "OCC(O)CO", "Oc1ccccc1", "c1ccncc1",
        "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "COCCOCCOC", "CC(=O)OCC",
        "CN1CCCC1", "NCc1ccccc1", "CN(C)c1ccccc1", "Cc1ccc(O)cc1", "O=C(O)c1ccc(O)cc1",
    ]
    n_per_mol = 30
    sl_size = 25
    n_rows = 3 * n_per_mol
    smis_pool = [base_smis[i % len(base_smis)] for i in range(n_rows)]
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    c_df = pd.DataFrame({
        "molecule_id": np.repeat(["m0", "m1", "m2"], n_per_mol),
        "formula_key": np.repeat(np.array([10, 20, 30], dtype=np.uint64), n_per_mol),
        "formula_rank": np.ones(n_rows, dtype=np.int32),
        "formula_llr": np.repeat(np.array([2.0, 1.5, 1.8], dtype=np.float64), n_per_mol),
        "key": [f"K{i:03d}" for i in range(n_rows)],
        "smiles": smis_pool,
        "pmid_count": np.array([max(0, 30 - (i % n_per_mol)) for i in range(n_rows)], dtype=np.int64),
        "patent_count": np.array([1 if (i % n_per_mol) < 10 else 0 for i in range(n_rows)], dtype=np.int64),
        "n_taxa": np.array([1 if (i % n_per_mol) < 5 else 0 for i in range(n_rows)], dtype=np.int64),
        **{f: np.array([(i % n_per_mol) < sl_size for i in range(n_rows)]) for f in score.ANNOTATION_FLAGS},
    })
    pq.write_table(pa.Table.from_pandas(c_df, preserve_index=False), cand_dir / "candidates.parquet")
    pq.write_table(pa.table({"molecule_id": ["m0", "m1", "m2"], "status": ["ok", "ok", "ok"]}), cand_dir / "molecules.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1", "config": {"top": 100},
        "input": {"spectra": str(spec_p), "spectra_sha256": spec_sha},
    }))

    r_sha = W.COMBINER["ranker"]["ranker_sha256"]
    cos_dir = tmp_path / "cos_cache"
    cos_dir.mkdir()
    # Strictly decreasing cosines per molecule so first 25 are cleanly shortlisted and last 5 are non-shortlisted!
    cos_vals = np.concatenate([
        np.linspace(0.75, 0.05, n_per_mol, dtype=np.float32),
        np.linspace(0.70, 0.04, n_per_mol, dtype=np.float32),
        np.linspace(0.72, 0.06, n_per_mol, dtype=np.float32),
    ])
    np.save(cos_dir / "pair_cosine.npy", cos_vals)
    np.save(cos_dir / "cosine.npy", cos_vals.astype(np.float64))
    np.save(cos_dir / "blind.npy", np.zeros(n_rows, dtype=np.float32))
    np.save(cos_dir / "row_mol.npy", np.repeat(np.arange(3, dtype=np.int64), n_per_mol))
    np.save(cos_dir / "query_vectors.npy", np.ones((3, 8), dtype=np.float32))
    pq.write_table(
        pa.table({
            "molecule_id": ["m0", "m1", "m2"], "mol": [0, 1, 2],
            "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"], "n_peaks": [2, 2, 2], "precursor_mz": [181.05, 137.024, 203.032],
        }),
        cos_dir / "spectra.parquet",
    )
    (cos_dir / "record.json").write_text(json.dumps({
        "contract": "cosines/v1", "ranker": {"sha256": r_sha, "run": "mock"},
        "candidates": {"path": str(cand_dir), "sha256": _sha256(cand_dir / "candidates.parquet"), "rows": n_rows, "molecules": 3},
        "spectra": {"path": str(spec_p), "sha256": spec_sha, "counts": {"rows": 3}},
        "counts": {"pairs": n_rows},
    }))

    fl1_p, fl2_p = tmp_path / "fl1.pt", tmp_path / "fl2.pt"
    _tiny_flare_model(31).save(fl1_p, extra={"intensity_transform": "linear"})
    _tiny_flare_model(47).save(fl2_p, extra={"intensity_transform": "linear"})

    comb_p = tmp_path / "combiner_v2.json"
    comb_cfg = scv2.validate_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "flare_v1", "flare_v2", "frag_loss_ana"],
        "channel_scales": {"ranker": 0.12, "flare_v1": 0.08, "flare_v2": 0.09, "frag_loss_ana": 1.0},
        "target_spectral_std": 2.4,
        "global_weights": {"ranker": 0.35, "flare_v1": 0.25, "flare_v2": 0.30, "frag_loss_ana": 0.10},
        "global_renorm": 2.8,
        "aprior_weight": 0.30,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": "legacy",
        "flare_v2_adduct_weights": "formate_equal",
    })
    scv2.save_config(comb_cfg, comb_p)

    ap_p = tmp_path / "aprior.json.gz"
    ap_mod = ApriorGBDTModel({
        "format_version": "aprior_gbdt/v1",
        "adduct_classes": ["pos_mh", "neg_mh", "pos_na_k"],
        "feature_names": list(FEATURE_NAMES),
        "heads": {
            c: {"base_margin": 0.0, "temperature": 1.0, "bias": 0.0, "trees": [{"feat": [0, -1, -1], "thresh": [120.0, 0.0, 0.0], "yes": [1, 0, 0], "no": [2, 0, 0], "missing": [1, 0, 0], "leaf": [0.0, 0.3, -0.3]}]}
            for c in ("pos_mh", "neg_mh", "pos_na_k")
        },
    })
    ap_mod.save(ap_p)

    # 1. Run baseline stage.run (to extract exact shortlist, prior, formula, spectral, fragment columns)
    out_base = tmp_path / "out_base"
    stage.run(cand_dir, spec_p, out_base, reference=None, weights="ranker-fragments", cosines=cos_dir, shortlist_size=sl_size, keep=n_per_mol, processes=1, threads=1, log=lambda *a: None)
    # 2. Run Wave D stage.run (omitting flare_adduct_weights so it inherits persisted values from combiner_v2.json!)
    out_wd = tmp_path / "out_wd"
    rec_wd = stage.run(
        cand_dir, spec_p, out_wd, reference=None, weights="ranker-fragments", cosines=cos_dir,
        shortlist_size=sl_size, keep=n_per_mol, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p,
        spectral_combiner_v2=comb_p, aprior_model=ap_p,
        processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_wd["config"]["flare"]["adduct_weights"] == "legacy"
    assert rec_wd["config"]["flare"]["flare_v2"]["adduct_weights"] == "formate_equal"

    # 3. Reconstruct exact fit_eval_combiner_v2 formula independently and assert < 1e-6 parity on EVERY row (shortlisted AND non-shortlisted!)
    rb = pq.read_table(out_base / "ranked.parquet").to_pandas()
    rw = pq.read_table(out_wd / "ranked.parquet").to_pandas()
    idx_cols = ["molecule_id", "key"]
    rb_k = rb.set_index(idx_cols).reindex(pd.MultiIndex.from_frame(c_df[idx_cols]))
    rw_k = rw.set_index(idx_cols).reindex(pd.MultiIndex.from_frame(c_df[idx_cols]))

    mols = ["m0", "m1", "m2"]
    mol_arr = np.repeat(np.arange(3, dtype=np.int64), n_per_mol)
    cfg_rf = combiner.configure("ranker-fragments", mols, score.Q, log=lambda *a: None)
    b_w = float(cfg_rf.weights["cosine"])
    frozen_pf = rb_k["prior"].to_numpy(np.float64) + rb_k["formula"].to_numpy(np.float64)
    # Exact stage-1 shortlist selection (matching stage.py identically; non-shortlist has 5 rows/mol!)
    from pipeline.isomer_rank import shortlist as _shortlist
    s1_base = frozen_pf + b_w * cos_vals.astype(np.float64)
    sl_idx = _shortlist.rows(mol_arr, s1_base, c_df["formula_rank"].to_numpy(np.int64), sl_size, first=None)
    assert len(sl_idx) == 3 * sl_size and len(sl_idx) < n_rows
    spec_r = stage.read_spectra(spec_p, mols, ranker_columns=True)
    fl_m = score_shortlist_multi(
        [fl1_p, fl2_p], mol_arr, sl_idx, [smis_pool[i] for i in sl_idx], spec_r, 3,
        adduct_weights_tables=[comb_cfg["flare_v1_adduct_weights"], comb_cfg["flare_v2_adduct_weights"]],
        pooling="weighted-mean", device="cpu", threads=1, processes=1, log=lambda *a: None,
    )
    ap_m = score_aprior_shortlist(ap_mod, mol_arr, sl_idx, [smis_pool[i] for i in sl_idx], spec_r, 3, processes=1, log=lambda *a: None)
    fla_all = np.nan_to_num(rb_k["fragment"].to_numpy(np.float64), nan=0.0)
    mean_anchor = FCV.compute_mean_anchor_spectral(cos_vals.astype(np.float64)[sl_idx], None, fla_all[sl_idx], b_w=b_w, c_w=0.0)
    ch_vals = {
        "ranker": cos_vals.astype(np.float64)[sl_idx],
        "flare_v1": fl_m[0]["flare_score"],
        "flare_v2": fl_m[1]["flare_score"],
        "frag_loss_ana": fla_all[sl_idx],
    }
    regimes = scv2.molecule_regimes_from_spectra(spec_r, 3)
    new_sp, _ = scv2.apply_combiner(comb_cfg, mol_arr, sl_idx, 3, ch_vals, mean_anchor, regimes, aprior_short=ap_m["aprior_centered"])
    expected_tot = frozen_pf + b_w * cos_vals.astype(np.float64)
    expected_tot[sl_idx] = frozen_pf[sl_idx] + new_sp

    got_tot = rw_k["score"].to_numpy(np.float64)
    max_diff = float(np.max(np.abs(got_tot - expected_tot)))
    assert max_diff < 1e-6, f"fit_eval_combiner_v2 vs stage.run parity failed: max_diff={max_diff}"
    # Verify exact identical ranked order across ALL 30 rows (including shortlisted vs non-shortlisted boundary!)
    perm_exp, _ = score.order(mol_arr, expected_tot, c_df["formula_rank"].to_numpy(np.int64), None, score.CUTOFF)
    assert list(rw["key"]) == [c_df["key"].iloc[i] for i in perm_exp]

    # 3b. Also verify exact end-to-end parity when frag_loss_ana is FROZEN at shipped 1.0 (neural-only channels)!
    comb_nofla_p = tmp_path / "combiner_v2_nofla.json"
    comb_nofla_cfg = scv2.validate_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "flare_v1", "flare_v2"],
        "channel_scales": {"ranker": 0.12, "flare_v1": 0.08, "flare_v2": 0.09},
        "target_spectral_std": 2.4,
        "global_weights": {"ranker": 0.40, "flare_v1": 0.25, "flare_v2": 0.35},
        "global_renorm": 2.8,
        "aprior_weight": 0.0,
        "flare_mode": "combined",
        "flare_v1_adduct_weights": "legacy",
        "flare_v2_adduct_weights": "formate_equal",
    })
    scv2.save_config(comb_nofla_cfg, comb_nofla_p)
    out_nofla = tmp_path / "out_nofla"
    stage.run(
        cand_dir, spec_p, out_nofla, reference=None, weights="ranker-fragments", cosines=cos_dir,
        shortlist_size=sl_size, keep=n_per_mol, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p,
        spectral_combiner_v2=comb_nofla_p, processes=1, threads=1, log=lambda *a: None,
    )
    rw_nf = pq.read_table(out_nofla / "ranked.parquet").to_pandas()
    rw_nf_k = rw_nf.set_index(idx_cols).reindex(pd.MultiIndex.from_frame(c_df[idx_cols]))
    mean_anchor_nf = FCV.compute_mean_anchor_spectral(cos_vals.astype(np.float64)[sl_idx], None, None, b_w=b_w, c_w=0.0)
    new_sp_nf, _ = scv2.apply_combiner(
        comb_nofla_cfg, mol_arr, sl_idx, 3,
        {"ranker": ch_vals["ranker"], "flare_v1": ch_vals["flare_v1"], "flare_v2": ch_vals["flare_v2"]},
        mean_anchor_nf, regimes,
    )
    exp_tot_nf = frozen_pf + b_w * cos_vals.astype(np.float64)
    exp_tot_nf[sl_idx] = frozen_pf[sl_idx] + fla_all[sl_idx] + new_sp_nf
    assert float(np.max(np.abs(rw_nf_k["score"].to_numpy(np.float64) - exp_tot_nf))) < 1e-6
    perm_nf, _ = score.order(mol_arr, exp_tot_nf, c_df["formula_rank"].to_numpy(np.int64), None, score.CUTOFF)
    assert list(rw_nf["key"]) == [c_df["key"].iloc[i] for i in perm_nf]

    # [M3, L2] --aprior-weight 0 without --aprior-model works with --spectral-combiner-v2
    out_ap0 = tmp_path / "out_ap0"
    stage.run(
        cand_dir, spec_p, out_ap0, reference=None, weights="ranker-fragments", cosines=cos_dir,
        shortlist_size=sl_size, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p,
        spectral_combiner_v2=comb_p, aprior_weight=0.0, processes=1, threads=1, log=lambda *a: None,
    )
    # [L2] aprior_model + aprior_weight=0 skips APRIOR scoring completely
    out_apskip = tmp_path / "out_apskip"
    rec_skip = stage.run(
        cand_dir, spec_p, out_apskip, reference=None, weights="ranker-fragments", cosines=cos_dir,
        shortlist_size=sl_size, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p,
        spectral_combiner_v2=comb_p, aprior_model=ap_p, aprior_weight=0.0, processes=1, threads=1, log=lambda *a: None,
    )
    assert rec_skip["config"]["aprior"]["skipped_zero_weight"] is True
    assert rec_skip["timing_s"]["aprior"] == 0.0

    # [L1] Mismatched flare_mode or flare_adduct_weights MUST fail fast
    with pytest.raises(ValueError, match="flare_mode="):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_badmode", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p, flare_mode="maxsim",
            spectral_combiner_v2=comb_p, aprior_weight=0.0, processes=1, threads=1, log=lambda *a: None,
        )
    with pytest.raises(ValueError, match="flare_v2_adduct_weights="):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_badaw", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, flare_checkpoint=fl1_p, flare_v2_checkpoint=fl2_p, flare_v2_adduct_weights="multi_adduct",
            spectral_combiner_v2=comb_p, aprior_weight=0.0, processes=1, threads=1, log=lambda *a: None,
        )

    # [M3] Missing FLARE v1 / FLARE v2 / GLACIER / ICEBERG channels assigned positive weight MUST fail fast
    with pytest.raises(ValueError, match="positive weight to 'flare_v1'"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_nofl1", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, flare_v2_checkpoint=fl2_p, spectral_combiner_v2=comb_p, aprior_weight=0.0,
            processes=1, threads=1, log=lambda *a: None,
        )
    with pytest.raises(ValueError, match="positive weight to 'flare_v2'"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_nofl2", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, flare_checkpoint=fl1_p, spectral_combiner_v2=comb_p, aprior_weight=0.0,
            processes=1, threads=1, log=lambda *a: None,
        )
    comb_glac = tmp_path / "comb_glac.json"
    scv2.save_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker", "glacier"],
        "channel_scales": {"ranker": 0.1, "glacier": 0.1},
        "target_spectral_std": 2.0,
        "global_weights": {"ranker": 0.5, "glacier": 0.5},
        "global_renorm": 2.0,
        "aprior_weight": 0.0,
    }, comb_glac)
    with pytest.raises(ValueError, match="positive weight to 'glacier'"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_noglac", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, spectral_combiner_v2=comb_glac, processes=1, threads=1, log=lambda *a: None,
        )
    comb_ice = tmp_path / "comb_ice.json"
    scv2.save_config({
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ["ranker"],
        "channel_scales": {"ranker": 0.1},
        "target_spectral_std": 2.0,
        "global_weights": {"ranker": 1.0},
        "global_renorm": 2.0,
        "iceberg_backfill_into_glacier": True,
        "aprior_weight": 0.0,
    }, comb_ice)
    with pytest.raises(ValueError, match="requires ICEBERG"):
        stage.run(
            cand_dir, spec_p, tmp_path / "out_noice", reference=None, weights="ranker-fragments", cosines=cos_dir,
            shortlist_size=sl_size, spectral_combiner_v2=comb_ice, processes=1, threads=1, log=lambda *a: None,
        )


def test_h3_l4_aprior_clean_non_e180_default_and_polarity_conditioning(tmp_path: Path):
    """[H3, L4] Verify train_aprior defaults to clean non_e180, conditions rare heads on polarity & MH heads on dual-polarity libs,
    and reports both weighted and non_e180 calibration metrics."""
    from pipeline.results.combiner_v2.scripts.train_aprior import train_aprior

    base_smis = ["CC(=O)O", "CCN(CC)CC", "Oc1ccccc1", "c1ccncc1", "OCC(O)CO", "COCCOCCOC"]
    rng = np.random.default_rng(7)
    rows = []
    for i in range(180):
        is_e180 = (i % 3 == 0)
        # Some non-e180 rows come from pos-only or neg-only libraries (has_pub_dual_lib=False)
        pos_only_lib = (not is_e180) and (i % 9 == 1)
        neg_only_lib = (not is_e180) and (i % 9 == 2)
        has_pos = not neg_only_lib
        has_neg = not pos_only_lib
        has_pub_dual = (not is_e180) and (not pos_only_lib) and (not neg_only_lib)
        rows.append({
            "inchikey14": f"POLIK{i:09d}",
            "molecule_key": f"POLIK{i:09d}",
            "smiles": base_smis[i % len(base_smis)],
            "cv_fold": i % 5,
            "is_e180_only": bool(is_e180),
            "n_spectra": 2,
            "n_libs": 1,
            "has_pos": bool(has_pos),
            "has_neg": bool(has_neg),
            "has_dual_lib": bool(not pos_only_lib and not neg_only_lib),
            "has_pub_dual_lib": bool(has_pub_dual),
            "y_pos_mh": int(has_pos and (i % 2 == 0)),
            "y_pos_na_k": int(has_pos and rng.integers(0, 2)),
            "y_pos_nh4": int(has_pos and rng.integers(0, 2)),
            "y_pos_h2o": int(has_pos and rng.integers(0, 2)),
            "y_neg_mh": int(has_neg and (i % 2 == 1)),
            "y_neg_formate": int(has_neg and rng.integers(0, 2)),
            "y_neg_cl": int(has_neg and rng.integers(0, 2)),
        })
    df = pd.DataFrame(rows)
    data_pq = tmp_path / "pol_aprior.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), data_pq)

    # Default: include_e180=False
    man_clean = train_aprior(data_pq, tmp_path / "out_clean", n_estimators=8, max_depth=3, early_stopping_rounds=4, processes=1, threads=2)
    prov_clean = man_clean["provenance"]
    assert prov_clean["include_e180"] is False
    m_clean = prov_clean["metrics_by_class"]
    assert m_clean["pos_mh"]["n_eligible"] == int(df["has_pub_dual_lib"].sum())
    assert m_clean["neg_mh"]["n_eligible"] == int(df["has_pub_dual_lib"].sum())
    assert m_clean["pos_na_k"]["n_eligible"] == int(((~df["is_e180_only"]) & df["has_pos"]).sum())
    assert m_clean["neg_formate"]["n_eligible"] == int(((~df["is_e180_only"]) & df["has_neg"]).sum())
    for cls, h in m_clean.items():
        for mk in ("oof_logloss_raw_weighted", "oof_logloss_cal_weighted", "oof_brier_cal_weighted",
                   "oof_logloss_raw_non_e180", "oof_logloss_cal_non_e180", "oof_brier_cal_non_e180", "oof_auroc_non_e180"):
            assert mk in h and h[mk] is not None and np.isfinite(h[mk]), f"{cls} missing {mk}"

    # Opt-in include_e180=True includes e180 rows and still reports both weighted & non_e180 calibration metrics
    man_all = train_aprior(data_pq, tmp_path / "out_all", include_e180=True, n_estimators=8, max_depth=3, early_stopping_rounds=4, processes=1, threads=2)
    prov_all = man_all["provenance"]
    assert prov_all["include_e180"] is True
    m_all = prov_all["metrics_by_class"]
    assert m_all["pos_mh"]["n_eligible"] == int(df["has_dual_lib"].sum())
    assert m_all["pos_h2o"]["n_eligible"] == int(((~df["is_e180_only"]) & df["has_pos"]).sum())  # water loss ALWAYS excludes e180


def test_m2_iceberg_backfill_scale_strictly_inside_fold():
    """[M2] Verify mean_within_mol_std ratio (ice_bf_scale) respects valid_mol_mask with ZERO validation-fold leakage."""
    mol_short, n_mols, _, _, _, _, ch = _synthetic_shortlist_fixture(n_mols=30, k_per_mol=10)
    tr_m = np.arange(n_mols) < 20
    val_rows = ~tr_m[mol_short]

    g_a = ch["glacier"].copy()
    i_a = ch["iceberg"].copy()
    scale_a = scv2.mean_within_mol_std(g_a, mol_short, n_mols, valid_mol_mask=tr_m) / scv2.mean_within_mol_std(i_a, mol_short, n_mols, valid_mol_mask=tr_m)

    # Wildly perturb validation-fold glacier/iceberg values -> training-fold scale MUST be bit-identical!
    g_b = g_a.copy()
    i_b = i_a.copy()
    g_b[val_rows] = g_b[val_rows] * 50.0 + 100.0
    i_b[val_rows] = i_b[val_rows] * 0.01 - 25.0
    scale_b = scv2.mean_within_mol_std(g_b, mol_short, n_mols, valid_mol_mask=tr_m) / scv2.mean_within_mol_std(i_b, mol_short, n_mols, valid_mol_mask=tr_m)
    assert scale_a == scale_b


def test_m3_m4_kaggle_upload_aprior_guards_and_smoke_iceberg_flags():
    """[M3, M4] Verify kaggle_upload validate_stack_options APRIOR guards and smoke_kaggle_stack ICEBERG energy-match flags."""
    K = _import_kaggle_upload()
    w_ens4 = K.notebook_set("ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable")

    # [M3] --aprior-weight 0 without --aprior-model allowed when --spectral-combiner-v2 is set
    K.validate_stack_options({"spectral_combiner_v2": "combiner_v2.json", "aprior_weight": 0.0}, w_ens4)

    # [M3] --aprior-weight > 0 without --aprior-model rejected even with --spectral-combiner-v2
    with pytest.raises(SystemExit, match="--aprior-weight requires --aprior-model"):
        K.validate_stack_options({"spectral_combiner_v2": "combiner_v2.json", "aprior_weight": 0.5}, w_ens4)

    # [M3] --aprior-model without --spectral-combiner-v2 rejected unless --aprior-weight > 0
    with pytest.raises(SystemExit, match="requires --aprior-weight > 0"):
        K.validate_stack_options({"aprior_model": "aprior_model.json.gz"}, w_ens4)
    with pytest.raises(SystemExit, match="requires --aprior-weight > 0"):
        K.validate_stack_options({"aprior_model": "aprior_model.json.gz", "aprior_weight": 0.0}, w_ens4)
    # Allowed when aprior_weight > 0
    K.validate_stack_options({"aprior_model": "aprior_model.json.gz", "aprior_weight": 0.5}, w_ens4)

    # [M4] Verify smoke_kaggle_stack.py passes locked ICEBERG energy-match settings when --iceberg is set
    smoke_src = (ROOT / "pipeline" / "results" / "combiner_v2" / "scripts" / "smoke_kaggle_stack.py").read_text()
    assert '"iceberg_energy_match": bool(args.iceberg)' in smoke_src
    assert '"iceberg_null_energy": "merge204060" if args.iceberg else "35ev"' in smoke_src
