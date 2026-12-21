"""Unit and integration tests for Wave 2 Clean Two-Stage Zero-Identity ListNet ranking stage."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from clean.adducts import ADDUCTS
from pipeline import run as PIPELINE_RUN
from pipeline import submission as SUBMISSION
from pipeline.formula.rules import mass_of, pack_keys, parse_formula
from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer import structures as ST
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import scorers as SR_SC
from pipeline.isomer_rank import setrank as SR
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import weights as W

ROOT = Path(__file__).resolve().parents[2]


def _fkey_and_mass(formula: str) -> tuple[np.uint64, float]:
    c = parse_formula(formula)
    assert c is not None
    return np.uint64(pack_keys(c[None, :])[0]), float(mass_of(c[None, :])[0])


def test_calibrated_ppm_features_zero_identity_and_adduct_centering(tmp_path: Path) -> None:
    """Calibrated MS1 ppm features center timsTOF adducts conservatively, leave Orbitrap at 0.0,
    and score true formulas higher than 5-ppm wrong formulas."""
    f_true, m_true = _fkey_and_mass("C10H12O2")
    f_alt, _ = _fkey_and_mass("C11H8N2")

    _, _, shift_mh = ADDUCTS["[M+H]+"]
    _, _, shift_mneg = ADDUCTS["[M-H]-"]
    # timsTOF dual-mode molecule shifted by exact timsTOF center (+2.0 ppm on [M+H]+, +0.6 ppm on [M-H]-)
    p_pos_ts = m_true * (1.0 + 2.0e-6) + shift_mh
    p_neg_ts = m_true * (1.0 + 0.6e-6) + shift_mneg
    # Orbitrap molecule centered at 0.0 ppm
    p_pos_orb = m_true + shift_mh

    spec_p = tmp_path / "spec.parquet"
    pd.DataFrame([
        {"molecule_id": "m_ts", "adduct": "[M+H]+", "precursor_mz": p_pos_ts, "instrument_type": "timsTOF",
         "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "m_ts", "adduct": "[M-H]-", "precursor_mz": p_neg_ts, "instrument_type": "timsTOF",
         "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "m_orb", "adduct": "[M+H]+", "precursor_mz": p_pos_orb, "instrument_type": "Orbitrap",
         "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
    ]).to_parquet(spec_p, index=False)

    mols = ["m_orb", "m_ts"]
    mol_arr = np.array([0, 0, 1, 1], dtype=np.int64)
    fkeys = np.array([f_true, f_alt, f_true, f_alt], dtype=np.uint64)
    feats = SR.compute_calibrated_ppm_features(spec_p, mols, mol_arr, fkeys)

    # True formula hits exact 0.0 log-likelihood (0 centered ppm error) on BOTH Orbitrap and timsTOF!
    assert feats["ppm_ll_mean"][0] == pytest.approx(0.0, abs=1e-4)
    assert feats["ppm_ll_mean"][2] == pytest.approx(0.0, abs=1e-4)
    # Wrong formula has strictly lower log-likelihood
    assert feats["ppm_ll_mean"][1] < feats["ppm_ll_mean"][0]
    assert feats["ppm_ll_mean"][3] < feats["ppm_ll_mean"][2]
    assert feats["ppm_has_dual"][2] == 1.0 and feats["ppm_has_dual"][0] == 0.0
    assert feats["ppm_dual_min_ll"][2] == pytest.approx(0.0, abs=1e-4)
    assert feats["ppm_dual_min_ll"][3] < 0.0


def test_excluded_keys_masking_and_linear_listnet_parity(tmp_path: Path) -> None:
    """load_excluded_keys/mask_excluded_keys work on .npy/.txt, and score_linear_listnet matches
    SetRankNet(n_layers=0) to 1e-6 while preserving exact Null-Query Collapse (spread == 0.0)."""
    # 1. Key exclusion
    npy_p = tmp_path / "keys.npy"
    np.save(npy_p, np.array(["BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA"], dtype="S14"))
    txt_p = tmp_path / "keys.txt"
    txt_p.write_text("BBBBBBBBBBBBBB\nAAAAAAAAAAAAAA\n")
    for p in (npy_p, txt_p):
        excl = SR.load_excluded_keys(p)
        mask = SR.mask_excluded_keys(["AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC", "BBBBBBBBBBBBBB"], excl)
        assert mask.tolist() == [True, False, True]

    # 2. Pure-NumPy L=0 parity vs PyTorch SetRankNet(n_layers=0)
    rng = np.random.default_rng(7)
    D = 12
    fnames = [f"feat_{i}" for i in range(D)]
    model = SR.SetRankNet(D, n_layers=0, residual_mode="linear_gated", feature_names=fnames)
    with torch.no_grad():
        model.feat_mean.copy_(torch.from_numpy(rng.normal(0.0, 1.0, D).astype(np.float32)))
        model.feat_std.copy_(torch.from_numpy(rng.uniform(0.5, 2.0, D).astype(np.float32)))
        act = np.ones(D, dtype=np.float32)
        act[3] = 0.0
        model.feat_active.copy_(torch.from_numpy(act))
        model.lin.weight.copy_(torch.from_numpy(rng.normal(0.0, 0.5, (1, D)).astype(np.float32)))

    X = rng.normal(0.0, 2.0, (25, D)).astype(np.float32)
    with torch.no_grad():
        pt_scores = model(torch.from_numpy(X)[None, :, :], torch.ones((1, 25), dtype=torch.bool)).numpy()[0]
    params = SR.extract_linear_listnet_params(model)
    np_scores = SR.score_linear_listnet(X, fnames, params)
    assert np.max(np.abs(pt_scores - np_scores)) < 1e-5

    # Exact Null-Query Collapse on zeroed inputs
    zero_scores = SR.score_linear_listnet(np.zeros((10, D), dtype=np.float32), fnames, params)
    assert float(zero_scores.max() - zero_scores.min()) == 0.0


def test_order_with_library_mode_continuous_hybrid_exact_and_legacy() -> None:
    """order_with_library_mode distinguishes continuous (no promotion), hybrid_exact (exact >= cutoff only,
    with tie_band), and legacy_cutoff (any >= cutoff)."""
    mol = np.array([0, 0, 0, 0], dtype=np.int64)
    sc = np.array([10.0, 8.0, 9.0, 5.0], dtype=np.float64)
    fr = np.array([1, 1, 1, 1], dtype=np.int64)
    # cand 0: no lib hit (highest Stage A score=10)
    # cand 1: exact=0.88 (score=8)
    # cand 2: exact=0.90 (score=9) -> within tie_band=0.05 of 0.90, cand 2 has higher score than cand 1
    # cand 3: cross-adduct only (exact=NaN, any=0.95, score=5)
    lib_ex = np.array([np.nan, 0.88, 0.90, np.nan], dtype=np.float64)
    lib_any = np.array([np.nan, 0.88, 0.90, 0.95], dtype=np.float64)

    p_cont, pr_cont = SR.order_with_library_mode(mol, sc, fr, lib_ex, lib_any, mode="continuous")
    assert p_cont.tolist() == [0, 2, 1, 3] and not pr_cont.any()

    p_hyb, pr_hyb = SR.order_with_library_mode(mol, sc, fr, lib_ex, lib_any, mode="hybrid_exact", cutoff=0.85, tie_band=0.05)
    # cand 3 (cross-adduct only) is NOT promoted; cand 2 and cand 1 ARE promoted (cand 2 beats cand 1 by score inside tie_band)
    assert p_hyb.tolist() == [2, 1, 0, 3]
    assert pr_hyb.tolist() == [False, True, True, False]

    p_leg, pr_leg = SR.order_with_library_mode(mol, sc, fr, lib_ex, lib_any, mode="legacy_cutoff", cutoff=0.70, tie_band=0.0)
    assert p_leg.tolist() == [3, 2, 1, 0]
    assert pr_leg.tolist() == [False, True, True, True]


def test_shipped_wave2_listnet_artifact_valid_and_zero_spread() -> None:
    """Shipped wave2_listnet_v2clean.json is valid, strictly zero-identity, has 0 CASMI/external_check rows
    in training_summary, and satisfies exact null-query collapse."""
    assert "wave2_listnet_v2clean" in W.COMBINER
    art = W.COMBINER["wave2_listnet_v2clean"]
    ln = art["listnet"]
    fnames = ln["params"]["feature_names"]
    SR.validate_feature_columns(fnames)
    assert len(fnames) == ln["n_params"]
    assert ln["training_summary"]["n_external_check_molecules_used"] == 0
    assert ln["training_summary"]["n_casmi_molecules_used"] == 0
    assert ln["training_summary"]["n_final_slice_t1_used"] == 0
    assert ln["training_summary"]["null_query_all_passed"] is True
    assert ln["training_summary"]["null_query_max_spread"] == 0.0
    zeros = np.zeros((8, len(fnames)), dtype=np.float32)
    z_sc = SR.score_linear_listnet(zeros, fnames, ln["params"])
    assert float(z_sc.max() - z_sc.min()) == 0.0


def test_stage_wave2_listnet_end_to_end_and_e180_masking(tmp_path: Path, monkeypatch) -> None:
    """stage.run() with --listnet-model and --e180-exclude-keys runs end-to-end, excludes e180 keys from
    direct library matching, applies Stage B + hybrid_exact ordering, and writes valid ranked/v4 output."""
    pytest.importorskip("rdkit")
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    fk0, m0 = _fkey_and_mass("C2H6O")
    fk1, _ = _fkey_and_mass("C2H4O2")

    pd.DataFrame([
        {"molecule_id": "m1", "spectrum_id": "s1", "adduct": "[M+H]+",
         "precursor_mz": m0 + ADDUCTS["[M+H]+"][2],
         "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
         "ms2_mzs": [31.0, 45.0], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    rows_df = pd.DataFrame([
        {"molecule_id": "m1", "formula_key": fk0, "formula_rank": np.int32(1), "formula_llr": 0.0,
         "key": keys[0], "smiles": smis[0], "pmid_count": np.int32(1), "patent_count": np.int32(0),
         "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}},
        {"molecule_id": "m1", "formula_key": fk1, "formula_rank": np.int32(2), "formula_llr": -2.0,
         "key": keys[1], "smiles": smis[1], "pmid_count": np.int32(1), "patent_count": np.int32(0),
         "n_taxa": np.int32(0), **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}},
    ])
    rows_df.to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    # Build a minimal valid ListNet model JSON (identical schema to wave2_listnet_v2clean.json)
    art = W.COMBINER["wave2_listnet_v2clean"]
    lm_path = tmp_path / "lm.json"
    lm_path.write_text(json.dumps(art))

    # Exclude keys[0] in e180 list
    e180_p = tmp_path / "e180.npy"
    np.save(e180_p, np.array([keys[0]], dtype="S14"))

    # Stub ranker_cosine, glacier_routed, fragments, analogues, obtainable, np_scores so test runs in <1s without checkpoints
    def fake_ranker_cosine(*a, per_checkpoint=None, **k):
        parts = [np.array([0.8, 0.2]), np.array([0.7, 0.3]), np.array([0.6, 0.4])]
        if per_checkpoint is not None:
            per_checkpoint["__ordered__"] = parts
        return np.mean(parts, axis=0), np.zeros(1, bool), {"model": "stub", "ranker_sha256": art["ranker_sha256"], "seconds": 0.0}

    def fake_glacier_routed(*a, rich_out=None, **k):
        if rich_out is not None:
            rich_out["sel"] = np.array([0, 1], dtype=np.int64)
            rich_out["rich_sel"] = np.zeros((2, len(SR.RICH_GLACIER_COLS)), dtype=np.float64)
            rich_out["rich_sel"][0, SR.RICH_GLACIER_COLS.index("glacier_pos_ent")] = 0.9
            rich_out["query_ctx"] = SR.extract_query_context_per_molecule({}, 1)
        return np.array([0.9, 0.1]), {"routed": True, "seconds": 0.0, "stores": [], "cache": None, "glacier": None,
                                      "pos_checkpoint": None, "pos_stores": [], "pos_cache": None,
                                      "neg_checkpoint": None, "neg_stores": [], "neg_cache": None,
                                      "neg_mode": "adduct_energy", "neg_instrument": "timsTOF"}

    monkeypatch.setattr(SR_SC, "ranker_cosine", fake_ranker_cosine)
    monkeypatch.setattr(SR_SC, "glacier_routed", fake_glacier_routed)
    monkeypatch.setattr(SR_SC, "fragments", lambda *a, **k: (np.array([0.2, -0.2]), np.array([0.0, 0.0]), {}))
    monkeypatch.setattr(SR_SC, "analogues", lambda *a, **k: (np.array([0.5, -0.5]), {}))
    monkeypatch.setattr("pipeline.isomer_rank.combiner.needs", lambda *a, **k: [])
    monkeypatch.setattr("pipeline.isomer_rank.annotation_kind.obtainable", lambda ks, tbl: np.zeros(len(ks), bool))
    monkeypatch.setattr("pipeline.isomer_rank.annotation_kind.default_table", lambda: tmp_path / "obt.parquet")
    monkeypatch.setattr("pipeline.isomer_rank.structure_prior.resolve_np_scores", lambda *a, **k: (np.zeros(2), {"source": "stub"}))

    rec = IR.run(
        cand_dir, spec_path, tmp_path / "out_ln", reference=None, weights="wave2_listnet_v2clean",
        listnet_model=lm_path, e180_exclude_keys=e180_p, processes=1, log=lambda *a: None,
    )
    assert rec["config"]["listnet"]["n_params"] == art["listnet"]["n_params"]
    assert rec["config"]["listnet"]["library_promotion"]["mode"] == "hybrid_exact"
    ranked = IR.read_ranked(tmp_path / "out_ln").to_pandas()
    assert list(ranked["key"]) == [keys[0], keys[1]]
    assert ranked["score"].iloc[0] > ranked["score"].iloc[1]


def test_wave2_cli_notebook_and_kaggle_upload_forwarding_and_invariance(tmp_path: Path, monkeypatch) -> None:
    """Wave 2 opt-in flags (--listnet-model, --e180-exclude-keys, --extra-ranker-file, --e180-exclude-keys-file)
    forward cleanly through run.py, submission.py, notebook.py, and kaggle_upload.py while preserving 100%
    default byte-for-byte invariance."""
    # 1. run.py & submission.py CLI forwarding
    got_run: dict = {}
    monkeypatch.setattr(PIPELINE_RUN, "run", lambda *a, **kw: got_run.update(kw) or {})
    monkeypatch.setattr("sys.argv", [
        "run.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--spectra-state", "raw",
        "--set", "listnet_model=/tmp/lm.json", "--set", "e180_exclude_keys=/tmp/e180.npy",
    ])
    PIPELINE_RUN.main()
    assert got_run["listnet_model"] == "/tmp/lm.json"
    assert got_run["e180_exclude_keys"] == "/tmp/e180.npy"

    got_sub: dict = {}
    monkeypatch.setattr(SUBMISSION, "run", lambda *a, **kw: got_sub.update(kw) or Path("/tmp/o/submission.csv"))
    monkeypatch.setattr("sys.argv", [
        "submission.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o",
        "--set", "listnet_model=wave2_listnet_v2clean", "--set", "e180_exclude_keys=/tmp/e180.npy",
    ])
    SUBMISSION.main()
    assert got_sub["listnet_model"] == "wave2_listnet_v2clean"
    assert got_sub["e180_exclude_keys"] == "/tmp/e180.npy"

    # 2. kaggle_upload.py patching + default invariance + Wave 2 ranker_dir bundling
    spec = importlib.util.spec_from_file_location("w2_kaggle_upload", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)

    raw_nb = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()
    assert K.notebook_source(None) == raw_nb
    assert K.notebook_source(None, stack_options={}) == raw_nb

    patched = K.notebook_source(
        "wave2_listnet_v2clean",
        stack_options={
            "glacier_pos": "s3_arm3.pt",
            "glacier_neg": "s2_neg.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
            "glacier_metric": "hybrid",
            "listnet_model": "wave2_listnet_v2clean",
            "e180_exclude_keys": "e180_only_keys.npy",
        },
    )
    ns: dict = {}
    exec(compile(patched, "patched_w2_nb.py", "exec"), ns)
    assert ns["WEIGHTS"] == "wave2_listnet_v2clean"
    assert ns["LISTNET_MODEL"] == "wave2_listnet_v2clean"
    assert ns["E180_EXCLUDE_KEYS"] == "e180_only_keys.npy"
    opts = ns["stack_options"](
        one_fn=lambda name: Path(f"/kaggle/input/ds/{name}"),
        copy_fn=lambda p, tag: Path(f"/tmp/{tag}/{p.name}"),
    )
    assert opts["listnet_model"] == "wave2_listnet_v2clean"
    assert opts["e180_exclude_keys"] == Path("/tmp/e180_exclude_keys/e180_only_keys.npy")

    # 3. ranker_dir bundling of --extra-ranker-file & --e180-exclude-keys-file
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
    e180_f = tmp_path / "e180.npy"; e180_f.write_bytes(b"keys")
    v2_f = tmp_path / "last.pt"; v2_f.write_bytes(b"v2ckpt")

    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "rout")
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "abc123")

    out_d = K.ranker_dir(
        weights="ranker",
        glacier_pos_file=f"{pos_f}:s3_arm3.pt",
        glacier_neg_file=f"{neg_f}:s2_neg.pt",
        omit_legacy_glacier=True,
        e180_exclude_keys_file=str(e180_f),
        extra_ranker_files=[f"{v2_f}:ranker_v2_clean.pt"],
    )
    m = json.loads((out_d / "ranker_manifest.json").read_text())
    assert "e180_only_keys.npy" in m["files"]
    assert "ranker_v2_clean.pt" in m["files"]
    assert not (out_d / "e180_only_keys.npy").is_symlink()
    assert not (out_d / "ranker_v2_clean.pt").is_symlink()
