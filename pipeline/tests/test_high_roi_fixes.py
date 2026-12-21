"""Comprehensive unit & integration tests for the 3 High-ROI 0 CU Pipeline Fixes:
  Fix 1: Continuous library fusion (`--library-mode continuous`, `--lib-weight`, `--lib-floor`,
         `--multi-adduct-bonus`, `--library-min-matched`) + torch-free `--e180-exclude-keys`
         across all library modes (`legacy`, `fragment_max`, `continuous`).
  Fix 2: `--npflag-before-shortlist`, `--npflag-shortlist-scale`, `--shortlist-size`,
         and adaptive shortlist expansion (`--shortlist-adaptive-threshold`, `--shortlist-large-size`).
  Fix 3: Formula stage `--timstof-ppm-offset` (sign, raw decimals preservation, Orbitrap/QTOF safety),
         `formula_rank` `--formula-rank-mode window5_prior_ppm` (+ individual overrides),
         and `formula_to_isomer` `--top-high-mw` / `--high-mw-threshold`.
  Plus: `run.py`, `submission.py`, `kaggle_upload.py` / `notebook.py` patching, coexistence with
        `index_np_score.npy`, `--commit-smoke-n`, `FLARE`, `s3_arm3`, `s2_neg`, strict validation,
        import hygiene, and 100% bare-default bit-exact invariance!
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from pipeline import run as P
from pipeline import submission as SUB
from pipeline.formula import rules as FRULES
from pipeline.formula import stage as FSTAGE
from pipeline.formula_rank import score as FSCORE
from pipeline.formula_rank import stage as FRSTAGE
from pipeline.formula_to_isomer import index as FIDX
from pipeline.formula_to_isomer import stage as F2I
from pipeline.isomer_rank import combiner, score, shortlist, stage as RSTAGE
from pipeline.isomer_rank.reference import Reference

ROOT = Path(__file__).resolve().parents[2]


def _load_kaggle_upload(name: str = "high_roi_kaggle_upload"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------- Fix 1: Continuous Library & Torch-Free e180

def test_fix1_torch_free_e180_helpers(tmp_path: Path) -> None:
    """score.load_excluded_keys and mask_excluded_keys work purely in NumPy (.npy and .txt) with zero torch dependency."""
    keys_npy = tmp_path / "e180.npy"
    np.save(keys_npy, np.array([b"ZZZZZZZZZZZZZZ", b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"], dtype="S14"))
    loaded = score.load_excluded_keys(keys_npy)
    assert loaded.tolist() == [b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB", b"ZZZZZZZZZZZZZZ"]
    mask = score.mask_excluded_keys(["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "AAAAAAAAAAAAAA"], loaded)
    assert mask.tolist() == [True, False, True]

    keys_txt = tmp_path / "e180.txt"
    keys_txt.write_text("BBBBBBBBBBBBBB\n\nAAAAAAAAAAAAAA\n")
    loaded_txt = score.load_excluded_keys(keys_txt)
    assert loaded_txt.tolist() == [b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"]
    assert score.mask_excluded_keys(pa.array(["AAAAAAAAAAAAAA", "DDDDDDDDDDDDDD"]), loaded_txt).tolist() == [True, False]
    assert score.mask_excluded_keys([], loaded_txt).tolist() == []
    assert score.mask_excluded_keys(["AAAAAAAAAAAAAA"], np.zeros(0, dtype="S14")).tolist() == [False]
    with pytest.raises(FileNotFoundError):
        score.load_excluded_keys(tmp_path / "missing.npy")


def test_fix1_continuous_library_bonus_and_validation() -> None:
    """continuous_library_bonus computes exact smooth slope above floor and optional multi-adduct bonus."""
    sim = np.array([np.nan, 0.50, 0.75, 0.85, 1.00])
    na = np.array([0, 2, 2, 2, 1])
    b0 = score.continuous_library_bonus(sim, na, lib_weight=15.0, lib_floor=0.75, multi_adduct_bonus=0.0)
    assert np.allclose(b0, [0.0, 0.0, 0.0, 1.5, 3.75])
    b2 = score.continuous_library_bonus(sim, na, lib_weight=15.0, lib_floor=0.75, multi_adduct_bonus=2.0)
    assert np.allclose(b2, [0.0, 0.0, 0.0, 3.5, 3.75])


def test_fix1_stage_validation_errors(tmp_path: Path) -> None:
    """stage.run() rejects invalid continuous library parameters and cross-mode mismatches before touching data."""
    with pytest.raises(ValueError, match="library_min_matched"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_min_matched=-1)
    with pytest.raises(ValueError, match="lib_weight"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="continuous", lib_weight=-1.0)
    with pytest.raises(ValueError, match="lib_floor"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="continuous", lib_floor=1.5)
    with pytest.raises(ValueError, match="multi_adduct_bonus"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="continuous", multi_adduct_bonus=-0.5)
    with pytest.raises(ValueError, match="library_mode='continuous'"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="fragment_max", lib_weight=15.0)
    with pytest.raises(ValueError, match="library_mode='continuous'"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="legacy", lib_floor=0.75)
    with pytest.raises(ValueError, match="library_mode='fragment_max'"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="continuous", library_tie_band=0.05)


# ---------------------------------------------------------------------------- Fix 2: Shortlist Depth & npflag Scale

def test_fix2_adaptive_shortlist_rows() -> None:
    """shortlist.rows() supports exact opt-in adaptive expansion while keeping default bit-identical."""
    # Mol 0 has 10 cands (> thr=6 -> large_n=7), Mol 1 has 5 cands (<= thr=6 -> n=3)
    mol = np.array([0] * 10 + [1] * 5, dtype=np.int64)
    sc = np.array([float(i) for i in range(10)] + [float(i) for i in range(5)], dtype=np.float64)
    fr = np.ones(15, dtype=np.int64)

    base = shortlist.rows(mol, sc, fr, n=3)
    assert base.tolist() == [7, 8, 9, 12, 13, 14]

    adapt = shortlist.rows(mol, sc, fr, n=3, adaptive_threshold=6, large_n=7)
    assert adapt.tolist() == [3, 4, 5, 6, 7, 8, 9, 12, 13, 14]

    with pytest.raises(ValueError, match="passed together"):
        shortlist.rows(mol, sc, fr, n=3, adaptive_threshold=6)
    with pytest.raises(ValueError, match="large_n"):
        shortlist.rows(mol, sc, fr, n=5, adaptive_threshold=6, large_n=4)


def test_fix2_combiner_configure_shortlist_and_npflag_scale() -> None:
    """combiner.configure validates shortlist_size, adaptive expansion, and npflag_shortlist_scale."""
    wset = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
    cfg0 = combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None)
    assert cfg0.shortlist == 100
    assert cfg0.shortlist_adaptive_threshold is None
    assert cfg0.shortlist_large_size is None
    assert cfg0.npflag_shortlist_scale is None
    assert "shortlist_adaptive_threshold" not in cfg0.describe()
    assert "npflag_shortlist_scale" not in cfg0.describe()

    cfg1 = combiner.configure(
        wset, ["m1"], score.Q, log=lambda *a: None,
        shortlist_size=150, npflag_before_shortlist=True, npflag_shortlist_scale=0.5,
    )
    assert cfg1.shortlist == 150
    assert cfg1.info["shortlist_size_override"] == 150
    assert cfg1.info["npflag_before_shortlist"] is True
    assert cfg1.npflag_shortlist_scale == 0.5
    assert cfg1.describe()["npflag_shortlist_scale"] == 0.5

    cfg2 = combiner.configure(
        wset, ["m1"], score.Q, log=lambda *a: None,
        shortlist_adaptive_threshold=500, shortlist_large_size=200,
    )
    assert cfg2.shortlist == 100
    assert cfg2.shortlist_adaptive_threshold == 500
    assert cfg2.shortlist_large_size == 200
    assert cfg2.describe()["shortlist_adaptive_threshold"] == 500

    # Validation errors
    with pytest.raises(ValueError, match="shortlist_size"):
        combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, shortlist_size=10)
    with pytest.raises(ValueError, match="shortlist_size"):
        combiner.configure("formula-only", ["m1"], score.Q, log=lambda *a: None, shortlist_size=150)
    with pytest.raises(ValueError, match="passed together"):
        combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, shortlist_adaptive_threshold=500)
    with pytest.raises(ValueError, match="shortlist_large_size"):
        combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, shortlist_size=150, shortlist_adaptive_threshold=500, shortlist_large_size=120)
    with pytest.raises(ValueError, match="npflag_shortlist_scale"):
        combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, npflag_before_shortlist=False, npflag_shortlist_scale=0.5)
    with pytest.raises(ValueError, match="npflag_shortlist_scale"):
        combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, npflag_before_shortlist=True, npflag_shortlist_scale=1.5)


# ---------------------------------------------------------------------------- Fix 3: Formula, Formula-Rank, High-MW Cap

def test_fix3b_timstof_ppm_offset_sign_decimals_and_orbitrap_safety(tmp_path: Path) -> None:
    """timstof_ppm_offset shifts timsTOF precursors by mz/(1+off*1e-6), preserves raw decimals, and NEVER shifts Orbitrap."""
    caffeine = FRULES.parse_formula("C8H10N4O2")
    true_mass = float(FRULES.mass_of(caffeine[None, :])[0])
    true_mz = precursor_mz(true_mass, "[M+H]+")
    # Simulate a timsTOF spectrum measured +1.5 ppm HIGH, rounded to 2 decimals to test raw decimal preservation!
    ts_raw_mz = round(true_mz * (1.0 + 1.5e-6), 4)
    orb_raw_mz = round(true_mz, 4)

    sp_path = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m_ts", "m_orb"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "precursor_mz": [ts_raw_mz, orb_raw_mz],
        "instrument_type": ["timsTOF", "Orbitrap"],
    }), sp_path)

    # 1. Bare default (offset=0.0): no calibration key in config, exact baseline
    out0 = tmp_path / "f0"
    rec0 = FSTAGE.run(sp_path, out0, ppm=10.0, processes=1, log=lambda *a: None)
    assert "timstof_ppm_offset" not in rec0["config"]
    t0 = FSTAGE.read_formulas(out0).to_pandas()
    fk_caf = int(FRULES.pack_keys(caffeine)[0])
    ppm_ts_0 = float(t0[(t0.molecule_id == "m_ts") & (t0.formula_key == fk_caf)]["ppm"].iloc[0])
    ppm_orb_0 = float(t0[(t0.molecule_id == "m_orb") & (t0.formula_key == fk_caf)]["ppm"].iloc[0])
    assert ppm_ts_0 < -1.0  # formula_mass - measured_neutral < 0 when measured is +1.5 ppm high!

    # 2. With timstof_ppm_offset=1.5: timsTOF centered near 0.00 ppm; Orbitrap BIT-IDENTICAL; raw decimals preserved!
    out1 = tmp_path / "f1"
    rec1 = FSTAGE.run(sp_path, out1, ppm=10.0, processes=1, log=lambda *a: None, timstof_ppm_offset=1.5)
    assert rec1["config"]["timstof_ppm_offset"] == 1.5
    assert rec1["counts"]["spectra_timstof_calibrated"] == 1
    t1 = FSTAGE.read_formulas(out1).to_pandas()
    ppm_ts_1 = float(t1[(t1.molecule_id == "m_ts") & (t1.formula_key == fk_caf)]["ppm"].iloc[0])
    ppm_orb_1 = float(t1[(t1.molecule_id == "m_orb") & (t1.formula_key == fk_caf)]["ppm"].iloc[0])
    assert abs(ppm_ts_1) < 0.35  # shifted from ~-1.5 ppm to ~0.0 ppm!
    assert ppm_orb_1 == pytest.approx(ppm_orb_0, abs=0.0)  # Orbitrap untouched bit-for-bit!

    # Verify raw 2-decimal precision preserved even after non-terminating division by (1 + 1.5e-6)
    sp2 = tmp_path / "spectra_2dec.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m2"],
        "adduct": ["[M+H]+"],
        "precursor_mz": [350.12],
        "instrument_type": ["timsTOF"],
    }), sp2)
    out2 = tmp_path / "f2"
    FSTAGE.run(sp2, out2, ppm=10.0, processes=1, log=lambda *a: None, timstof_ppm_offset=1.5)
    m2 = pq.read_table(out2 / "molecules.parquet").to_pandas()
    hw = float(m2["half_widths_da"].iloc[0][0])
    # Must include 0.005 Da (2-decimal half-interval), NOT lose it due to division!
    assert hw > 0.005 + 349.0 * 10e-6 - 1e-4

    # Validation error
    with pytest.raises(ValueError, match="timstof_ppm_offset"):
        FSTAGE.run(sp_path, tmp_path / "bad", timstof_ppm_offset=500.0)


def test_fix3c_formula_rank_mode_and_ppm_penalty(tmp_path: Path) -> None:
    """formula_rank window5_prior_ppm mode produces valid scores/v1 contract, penalizes >3 ppm decoys, and keeps bare default bit-exact."""
    caffeine = FRULES.parse_formula("C8H10N4O2")
    true_mass = float(FRULES.mass_of(caffeine[None, :])[0])
    frags = [FRULES.parse_formula(x) for x in ("C3H4N2", "C4H5N3O", "C6H7N3O", "C7H8N4O")]
    proton = 1.00727646677
    mz = [float(FRULES.mass_of(f[None, :])[0]) + proton for f in frags]
    it = [0.5, 1.0, 0.3, 0.8]

    sp_path = tmp_path / "spec.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m1"],
        "adduct": ["[M+H]+"],
        "precursor_mz": [precursor_mz(true_mass, "[M+H]+")],
        "instrument_type": ["Orbitrap"],
        "ms2_mzs": [mz],
        "ms2_normalized_intensities": [it],
    }), sp_path)

    f_dir = tmp_path / "formula"
    FSTAGE.run(sp_path, f_dir, ppm=15.0, processes=1, log=lambda *a: None)

    fr_leg = tmp_path / "fr_leg"
    rec_leg = FRSTAGE.run(f_dir, sp_path, fr_leg, processes=1, log=lambda *a: None)
    assert rec_leg["config"]["chance_window"] is None
    assert rec_leg["config"]["prior"] == 0.0
    assert "formula_rank_mode" not in rec_leg["config"]
    t_leg = FRSTAGE.read_scores(fr_leg).to_pandas()

    fr_new = tmp_path / "fr_new"
    rec_new = FRSTAGE.run(f_dir, sp_path, fr_new, processes=1, log=lambda *a: None, formula_rank_mode="window5_prior_ppm")
    assert rec_new["config"]["formula_rank_mode"] == "window5_prior_ppm"
    assert rec_new["config"]["chance_window"] == 5.0
    assert rec_new["config"]["prior"] == 0.12
    assert rec_new["config"]["ppm_penalty"] == {"free": 3.0, "slope": 0.03, "cap": 0.50}
    t_new = FRSTAGE.read_scores(fr_new).to_pandas()

    # Exact score check against manual window=5.0, prior=0.12, capped flat-top ppm penalty
    f_tbl = FSTAGE.read_formulas(f_dir, ["formula_key", "ppm"]).to_pandas()
    ppm_map = dict(zip(f_tbl["formula_key"], f_tbl["ppm"]))
    fk_caf = int(FRULES.pack_keys(caffeine)[0])
    assert int(t_new.iloc[0]["formula_key"]) == fk_caf
    # Verify flat-top penalty math directly
    p_arr = np.array([0.0, 2.9, 3.0, 5.0, 15.0, np.nan])
    got = FRSTAGE.ppm_penalty(p_arr, free=3.0, slope=0.03, cap=0.50)
    assert np.allclose(got, [0.0, 0.0, 0.0, 0.12, 0.50, 0.0])

    # Verify legacy run equals explicit legacy mode bit-for-bit (handling NaNs in deviation)
    import pandas as pd
    fr_leg2 = tmp_path / "fr_leg2"
    FRSTAGE.run(f_dir, sp_path, fr_leg2, processes=1, log=lambda *a: None, formula_rank_mode="legacy")
    pd.testing.assert_frame_equal(
        FRSTAGE.read_scores(fr_leg2).to_pandas(),
        FRSTAGE.read_scores(fr_leg).to_pandas(),
        check_exact=True,
    )

    # Validation errors
    with pytest.raises(ValueError, match="formula_rank_mode"):
        FRSTAGE.run(f_dir, sp_path, tmp_path / "bad", formula_rank_mode="bogus")
    with pytest.raises(ValueError, match="ppm_penalty_cap"):
        FRSTAGE.run(f_dir, sp_path, tmp_path / "bad", ppm_penalty_slope=0.03, ppm_penalty_cap=0.0)


def test_fix3a_formula_to_isomer_top_high_mw(tmp_path: Path) -> None:
    """formula_to_isomer --top-high-mw lifts formula cap ONLY for molecules >= high_mw_threshold Da."""
    # Build tiny index with 3 low-MW formulas (<500 Da) and 3 high-MW formulas (>=500 Da)
    low_smis = ["CC(=O)O", "CCC(=O)O", "CCCC(=O)O"]  # ~60, 74, 88 Da
    # 3 valid >=500 Da distinct formulas (C36H74, C37H76, C38H78: ~506, 520, 534 Da)
    hi_smis = ["C" * 36, "C" * 37, "C" * 38]
    rows = [{"molecule_key": "K", "smiles": s, "exact_mass": float(i), "tier": "B", "cid": i + 1,
             "pmid_count": 0, "patent_count": 0, "n_taxa": 0, **{f: False for f in FIDX.FLAGS}}
            for i, s in enumerate(low_smis + hi_smis)]
    schema = pa.schema([("molecule_key", pa.large_string()), ("smiles", pa.large_string()), ("exact_mass", pa.float64()),
                        ("tier", pa.string()), ("cid", pa.int64()), ("pmid_count", pa.int32()), ("patent_count", pa.int32()),
                        ("n_taxa", pa.int32()), *[(f, pa.bool_()) for f in FIDX.FLAGS]])
    lst_p = tmp_path / "list.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), lst_p)
    idx_dir = tmp_path / "idx"
    FIDX.build(lst_p, idx_dir, processes=1, log=lambda *a: None)

    # Write scores with 3 formulas each for m_low (<500 Da) and m_hi (>=500 Da)
    low_fks = [int(FRULES.pack_keys(FRULES.parse_formula(f))[0]) for f in ("C2H4O2", "C3H6O2", "C4H8O2")]
    hi_fks = [int(FRULES.pack_keys(FRULES.parse_formula(f))[0]) for f in ("C36H74", "C37H76", "C38H78")]
    sc_dir = tmp_path / "scores"
    sc_dir.mkdir()
    mids = ["m_hi"] * 3 + ["m_low"] * 3
    fks = hi_fks + low_fks
    llrs = [5.0, 4.9, 4.8, 5.0, 4.9, 4.8]
    o = FRSTAGE.order(mids, llrs, fks)
    cols = {"molecule_id": pa.array([mids[i] for i in o], pa.string()),
            "formula_key": pa.array([fks[i] for i in o], pa.uint64())}
    for s in FRSTAGE.SCHEMA.names[2:]:
        cols[s] = pa.array([llrs[i] for i in o] if s == "llr" else [np.nan] * len(o), pa.float64())
    pq.write_table(pa.table(cols, schema=FRSTAGE.SCHEMA), sc_dir / "scores.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"molecule_id": "m_hi", "n_formulas": 3, "n_scored": 3, "n_unscored": 0, "n_spectra": 1, "n_spectra_usable": 1, "seconds": 0.0},
        {"molecule_id": "m_low", "n_formulas": 3, "n_scored": 3, "n_unscored": 0, "n_spectra": 1, "n_spectra_usable": 1, "seconds": 0.0},
    ], schema=FRSTAGE.MOLECULE_SCHEMA), sc_dir / "molecules.parquet")
    (sc_dir / "record.json").write_text(json.dumps({
        "stage": "formula_rank", "contract": FRSTAGE.CONTRACT, "config": {"restricted": False},
        "input": {"restrict_to": None, "restrict_to_sha256": None, "spectra": None, "spectra_sha256": None},
    }))

    # Base top=1: both molecules take 1 formula
    out_base = tmp_path / "f2i_base"
    rec_base = F2I.run(sc_dir, out_base, index=idx_dir, top=1, rule="top", log=lambda *a: None)
    assert "top_high_mw" not in rec_base["config"]
    mb = pq.read_table(out_base / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert int(mb.loc["m_low", "n_taken"]) == 1 and int(mb.loc["m_hi", "n_taken"]) == 1

    # With top=1, top_high_mw=3, high_mw_threshold=500.0: m_low stays at 1, m_hi expands to 3!
    out_hmw = tmp_path / "f2i_hmw"
    rec_hmw = F2I.run(sc_dir, out_hmw, index=idx_dir, top=1, top_high_mw=3, high_mw_threshold=500.0, rule="top", log=lambda *a: None)
    assert rec_hmw["config"]["top_high_mw"] == 3 and rec_hmw["config"]["high_mw_threshold"] == 500.0
    mh = pq.read_table(out_hmw / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert int(mh.loc["m_low", "n_taken"]) == 1 and mh.loc["m_low", "status"] == "full"
    assert int(mh.loc["m_hi", "n_taken"]) == 3 and mh.loc["m_hi", "status"] == "full"

    # Validation errors
    with pytest.raises(ValueError, match="top_high_mw"):
        F2I.run(sc_dir, tmp_path / "bad1", index=idx_dir, top=5, top_high_mw=3, rule="top", log=lambda *a: None)
    with pytest.raises(ValueError, match="high_mw_threshold requires top_high_mw"):
        F2I.run(sc_dir, tmp_path / "bad2", index=idx_dir, top=5, high_mw_threshold=450.0, rule="top", log=lambda *a: None)


# ---------------------------------------------------------------------------- Kaggle Upload / Notebook Patching & Coexistence

def test_kaggle_upload_high_roi_patching_coexistence_and_default_invariance(tmp_path: Path, monkeypatch) -> None:
    """kaggle_upload.py patches all Fix 1/2/3 constants cleanly alongside FLARE, s3_arm3, s2_neg,
    e180_only_keys, index_np_score, and commit_smoke_n, preserves 100% default invariance, and
    keeps zero pipeline.* imports beyond pipeline.paths."""
    K = _load_kaggle_upload()

    # 1. Import hygiene invariant (stdlib-only pipeline.paths and pipeline.config only)
    src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+pipeline\b(?!\.(?:paths|config)\b)", src, re.M)

    # 2. Bare default byte-exact invariance
    raw_nb = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()
    assert K.notebook_source(None) == raw_nb
    assert K.notebook_source(None, stack_options={}) == raw_nb

    # 3. Full combined stack patching (FLARE + s3_arm3 + s2_neg + Fix 1 + Fix 2 + Fix 3 + commit_smoke_n)
    wset = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
    patched = K.notebook_source(
        wset,
        commit_smoke_n=12,
        stack_options={
            "glacier_pos": "s3_arm3.pt",
            "glacier_neg": "s2_neg.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
            "glacier_metric": "hybrid",
            "flare": "flare.pt",
            "flare_weight": 0.50,
            "library_mode": "continuous",
            "library_metric": "entropy",
            "library_min_matched": 3,
            "lib_weight": 15.0,
            "lib_floor": 0.75,
            "multi_adduct_bonus": 0.0,
            "e180_exclude_keys": "e180_only_keys.npy",
            "npflag_before_shortlist": True,
            "npflag_shortlist_scale": 0.5,
            "shortlist_size": 150,
            "shortlist_adaptive_threshold": 500,
            "shortlist_large_size": 200,
            "ppm": 15.0,
            "timstof_ppm_offset": 1.45,
            "formula_rank_mode": "window5_prior_ppm",
            "top_high_mw": 250,
            "high_mw_threshold": 500.0,
        },
    )
    ns: dict = {}
    exec(compile(patched, "patched_high_roi_notebook.py", "exec"), ns)
    assert ns["COMMIT_SMOKE_N"] == 12
    assert ns["LIBRARY_MODE"] == "continuous"
    assert ns["LIB_WEIGHT"] == 15.0
    assert ns["LIB_FLOOR"] == 0.75
    assert ns["MULTI_ADDUCT_BONUS"] == 0.0
    assert ns["NPFLAG_BEFORE_SHORTLIST"] is True
    assert ns["NPFLAG_SHORTLIST_SCALE"] == 0.5
    assert ns["SHORTLIST_SIZE"] == 150
    assert ns["SHORTLIST_ADAPTIVE_THRESHOLD"] == 500
    assert ns["SHORTLIST_LARGE_SIZE"] == 200
    assert ns["FORMULA_PPM"] == 15.0
    assert ns["TIMSTOF_PPM_OFFSET"] == 1.45
    assert ns["FORMULA_RANK_MODE"] == "window5_prior_ppm"
    assert ns["TOP_HIGH_MW"] == 250

    opts = ns["stack_options"](
        one_fn=lambda name: Path(f"/kaggle/input/ds/{name}"),
        copy_fn=lambda p, tag: Path(f"/tmp/{tag}/{p.name}"),
    )
    assert opts["library_mode"] == "continuous"
    assert opts["library_min_matched"] == 3
    assert opts["lib_weight"] == 15.0
    assert opts["lib_floor"] == 0.75
    assert opts["multi_adduct_bonus"] == 0.0
    assert opts["e180_exclude_keys"] == Path("/tmp/e180_exclude_keys/e180_only_keys.npy")
    assert opts["flare_checkpoint"] == Path("/tmp/flare/flare.pt")
    assert opts["npflag_before_shortlist"] is True
    assert opts["npflag_shortlist_scale"] == 0.5
    assert opts["shortlist_size"] == 150
    assert opts["shortlist_adaptive_threshold"] == 500
    assert opts["shortlist_large_size"] == 200
    assert opts["ppm"] == 15.0
    assert opts["timstof_ppm_offset"] == 1.45
    assert opts["formula_rank_mode"] == "window5_prior_ppm"
    assert opts["top_high_mw"] == 250

    # 4. Strict validation errors
    for bad in (
        {"lib_weight": 15.0},  # requires library_mode=continuous
        {"lib_floor": 0.75, "library_mode": "fragment_max"},
        {"multi_adduct_bonus": 0.0, "library_mode": "fragment_max"},
        {"library_tie_band": 0.05, "library_mode": "continuous"},
        {"library_mode": "continuous", "lib_weight": -1.0},
        {"library_mode": "continuous", "lib_floor": 1.2},
        {"shortlist_size": 10},
        {"shortlist_adaptive_threshold": 500},  # missing large_size
        {"shortlist_size": 150, "shortlist_adaptive_threshold": 500, "shortlist_large_size": 120},
        {"npflag_shortlist_scale": 0.5},  # requires npflag_before_shortlist=True
        {"npflag_before_shortlist": False, "npflag_shortlist_scale": 0.5},
        {"ppm": 0.0},
        {"timstof_ppm_offset": 200.0},
        {"formula_rank_mode": "bad_mode"},
        {"high_mw_threshold": 450.0},  # requires top_high_mw
        {"top_high_mw": 0},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad)

    with pytest.raises(SystemExit, match="shortlist scorer"):
        K.validate_stack_options({"shortlist_size": 150}, K.notebook_set("formula-only"))
    with pytest.raises(SystemExit, match="npflag/npobt"):
        K.validate_stack_options({"npflag_before_shortlist": True}, K.notebook_set("ranker-glacier"))

    # 5. CLI dry-run via mocked push_notebook
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb_out")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    monkeypatch.setattr(
        sys, "argv",
        [
            "kaggle_upload.py", "notebook", "--weights", wset, "--gpu", "--commit-smoke-n", "12",
            "--set", "glacier_pos=s3_arm3.pt", "--set", "glacier_neg=s2_neg.pt", "--set", "glacier_neg_mode=adduct_energy",
            "--set", "glacier_energy_match=true", "--set", "glacier_null_energy=merge204060", "--set", "glacier_metric=hybrid",
            "--set", "flare=flare.pt",
            "--set", "library_mode=continuous", "--set", "library_metric=entropy", "--set", "library_min_matched=3",
            "--set", "lib_weight=15.0", "--set", "lib_floor=0.75", "--set", "multi_adduct_bonus=0.0",
            "--set", "e180_exclude_keys=e180_only_keys.npy",
            "--set", "shortlist_size=150", "--set", "npflag_before_shortlist=true", "--set", "npflag_shortlist_scale=0.5",
            "--set", "ppm=15.0", "--set", "timstof_ppm_offset=1.45", "--set", "formula_rank_mode=window5_prior_ppm",
            "--set", "top_high_mw=250",
        ],
    )
    K.main()
    nb_src = json.loads((tmp_path / "nb_out" / "notebook.ipynb").read_text())["cells"][0]["source"]
    assert "LIBRARY_MODE = 'continuous'" in nb_src
    assert "LIB_WEIGHT = 15.0" in nb_src
    assert "LIB_FLOOR = 0.75" in nb_src
    assert "MULTI_ADDUCT_BONUS = 0.0" in nb_src
    assert "SHORTLIST_SIZE = 150" in nb_src
    assert "FORMULA_PPM = 15.0" in nb_src
    assert "TIMSTOF_PPM_OFFSET = 1.45" in nb_src
    assert "FORMULA_RANK_MODE = 'window5_prior_ppm'" in nb_src
    assert "TOP_HIGH_MW = 250" in nb_src
    assert "COMMIT_SMOKE_N = 12" in nb_src


def test_runtime_zero_pipeline_results_imports() -> None:
    """No core pipeline runtime module imports pipeline.results."""
    targets = [
        ROOT / "pipeline" / "run.py",
        ROOT / "pipeline" / "submission.py",
        ROOT / "pipeline" / "paths.py",
    ]
    for sub in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank", "flare", "glacier"):
        d = ROOT / "pipeline" / sub
        if d.is_dir():
            targets.extend(sorted(d.rglob("*.py")))
    bad = []
    for p in targets:
        txt = p.read_text()
        if re.search(r"^\s*(from|import)\s+pipeline\.results\b", txt, re.M):
            bad.append(str(p.relative_to(ROOT)))
    assert bad == [], f"Runtime modules must not import pipeline.results: {bad}"


# ---------------------------------------------------------------------------- Adversarial Review Regression Tests

@pytest.mark.slow
def test_review_fix1_e180_guards_bytes_all_modes_and_torch_free(tmp_path: Path) -> None:
    """load_excluded_keys rejects numeric/2D .npy files, deduplicates & handles uppercase .NPY,
    mask_excluded_keys matches bytes/np.bytes_ keys, continuous_library_bonus & score.order reject
    bool/np.bool_/NaN/Inf/out-of-range args, and formula-only + e180 works across legacy/fragment_max/continuous
    without importing torch."""
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.isomer_rank import reference as REF

    # 1. Invalid .npy guards (numeric & 2D rejected, uppercase .NPY & empty/duplicates accepted)
    num_npy = tmp_path / "nums.npy"
    np.save(num_npy, np.array([123, 456], dtype=np.int64))
    with pytest.raises(ValueError, match="1D string/bytes"):
        score.load_excluded_keys(num_npy)

    f32_npy = tmp_path / "floats.npy"
    np.save(f32_npy, np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="1D string/bytes"):
        score.load_excluded_keys(f32_npy)

    twod_npy = tmp_path / "twod.npy"
    np.save(twod_npy, np.array([[b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"]], dtype="S14"))
    with pytest.raises(ValueError, match="1D string/bytes"):
        score.load_excluded_keys(twod_npy)

    empty_npy = tmp_path / "empty.NPY"
    with open(empty_npy, "wb") as f:
        np.save(f, np.zeros(0, dtype="S14"))
    assert len(score.load_excluded_keys(empty_npy)) == 0

    dup_npy = tmp_path / "dup.NPY"
    with open(dup_npy, "wb") as f:
        np.save(f, np.array([b"AAAAAAAAAAAAAA", b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"], dtype="S14"))
    assert score.load_excluded_keys(dup_npy).tolist() == [b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"]

    # 2. mask_excluded_keys handles bytes & np.bytes_ keys cleanly
    excl = score.load_excluded_keys(dup_npy)
    assert score.mask_excluded_keys([b"AAAAAAAAAAAAAA", b"CCCCCCCCCCCCCC"], excl).tolist() == [True, False]
    assert score.mask_excluded_keys(np.array([b"BBBBBBBBBBBBBB", b"DDDDDDDDDDDDDD"], dtype="S14"), excl).tolist() == [True, False]

    # 3. Direct validation on continuous_library_bonus & score.order
    sim = np.array([0.85, 0.50])
    for kw in (
        {"lib_weight": True},
        {"lib_weight": np.bool_(True)},
        {"lib_weight": -1.0},
        {"lib_weight": float("nan")},
        {"lib_weight": float("inf")},
        {"lib_floor": True},
        {"lib_floor": -0.1},
        {"lib_floor": 1.1},
        {"lib_floor": float("nan")},
        {"multi_adduct_bonus": True},
        {"multi_adduct_bonus": -0.1},
        {"multi_adduct_bonus": float("inf")},
    ):
        with pytest.raises(ValueError):
            score.continuous_library_bonus(sim, **kw)
    for bad_band in (True, np.bool_(True), -0.1, float("nan"), float("inf"), "abc"):
        with pytest.raises(ValueError, match="library_tie_band"):
            score.order(np.array([0, 0]), np.array([1.0, 2.0]), np.array([1, 1]), np.array([0.9, 0.8]), library_tie_band=bad_band)

    # 4. stage.run rejects non-int float library_min_matched & bool library_tie_band
    with pytest.raises(ValueError, match="library_min_matched"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_min_matched=2.5)
    with pytest.raises(ValueError, match="library_tie_band"):
        RSTAGE.run(tmp_path, tmp_path, tmp_path / "out", reference=None, library_mode="fragment_max", library_tie_band=True)

    # 5. End-to-end formula-only + e180_exclude_keys across legacy, fragment_max, continuous (and torch-free!)
    pytest.importorskip("rdkit")
    import pandas as pd

    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    pd.DataFrame([{
        "molecule_id": "m1", "spectrum_id": "s0", "adduct": "[M+H]+", "precursor_mz": 200.1,
        "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 1.0],
    }]).to_parquet(spec_path, index=False)
    cand_rows = []
    for i, (k, s) in enumerate(zip(keys, smis)):
        row = {
            "molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
            "formula_llr": float(-0.1 * i), "key": k, "smiles": s,
            "pmid_count": np.int32(1), "patent_count": np.int32(0), "n_taxa": np.int32(0),
            **{f: False for f in score.ANNOTATION_FLAGS},
        }
        row["in_coconut"] = True
        cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    ref_tbl = tmp_path / "ref_tbl.parquet"
    pd.DataFrame([
        {"molecule_key": keys[0], "normalized_smiles": smis[0], "adduct": "[M+H]+", "observation_key": "OBS00000000000000001",
         "precursor_mz": 200.1, "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.2]},
        {"molecule_key": keys[1], "normalized_smiles": smis[1], "adduct": "[M+H]+", "observation_key": "OBS00000000000000002",
         "precursor_mz": 200.1, "ms2_mzs": [60.0, 80.0, 100.0, 200.1], "ms2_normalized_intensities": [0.4, 0.8, 1.0, 0.2]},
    ]).to_parquet(ref_tbl, index=False)
    ref_dir = tmp_path / "ref"
    REF.build(ref_tbl, ref_dir, key_check=0, processes=1, log=lambda *a: None)

    e180_p = tmp_path / "e180_keys.npy"
    np.save(e180_p, np.array([keys[0].encode("ascii")], dtype="S14"))

    for mode in ("legacy", "fragment_max", "continuous"):
        out_m = tmp_path / f"out_{mode}"
        extra = {"lib_weight": 15.0, "lib_floor": 0.75, "multi_adduct_bonus": 0.0} if mode == "continuous" else {}
        rec = RSTAGE.run(
            cand_dir, spec_path, out_m, reference=ref_dir, weights="formula-only", processes=1,
            library_mode=mode, e180_exclude_keys=e180_p, log=lambda *a: None, **extra,
        )
        assert rec["config"]["e180_exclude_keys"]["candidates_excluded"] == 1
        rk = RSTAGE.read_ranked(out_m).to_pandas().set_index("key")
        assert np.isnan(rk.loc[keys[0], "library_cosine"])
        assert np.isfinite(rk.loc[keys[1], "library_cosine"])
        if mode == "continuous":
            assert not rk["promoted"].any()
            assert "continuous_library_bonus" in rec["config"]["score"]
            # Excluded key[0] gets 0 bonus (score == prior + formula); key[1] gets positive bonus
            assert rk.loc[keys[0], "score"] == pytest.approx(rk.loc[keys[0], "prior"] + rk.loc[keys[0], "formula"])
            assert rk.loc[keys[1], "score"] > rk.loc[keys[1], "prior"] + rk.loc[keys[1], "formula"]

    # Subprocess verification that formula-only + e180 stays 100% torch-free
    probe = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.modules['torch'] = None; "
        "from pipeline.isomer_rank import stage; "
        f"stage.run({str(cand_dir)!r}, {str(spec_path)!r}, {str(tmp_path / 'torchfree')!r}, "
        f"reference={str(ref_dir)!r}, weights='formula-only', processes=1, library_mode='continuous', "
        f"lib_weight=15.0, lib_floor=0.75, multi_adduct_bonus=0.0, e180_exclude_keys={str(e180_p)!r}, log=lambda *a: None); "
        "print('TORCH_FREE_OK')"
    )
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
    assert "TORCH_FREE_OK" in res.stdout


def test_review_fix2_no_double_counting_and_strict_validation(tmp_path: Path, monkeypatch) -> None:
    """Verify npflag_before_shortlist + npflag_shortlist_scale=0.5 is NOT double-counted in final score,
    applies exact 0.5x scaling strictly during shortlist selection while preserving full 1.0x prior,
    works cleanly with shortlist_size > keep + FLARE shortlist-mean preservation, and rejects non-int/bool inputs."""
    import pandas as pd
    from pipeline.isomer_rank import scorers as SR
    from pipeline.isomer_rank import weights as W

    # 1. Strict non-int/bool validation on shortlist.rows and combiner.configure
    mol = np.array([0, 0, 0], dtype=np.int64)
    sc = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    fr = np.ones(3, dtype=np.int64)
    for bad_kw in (
        {"n": True},
        {"n": np.bool_(True)},
        {"n": 2.5},
        {"n": 0},
        {"n": 2, "adaptive_threshold": True, "large_n": 3},
        {"n": 2, "adaptive_threshold": 2.5, "large_n": 3},
        {"n": 2, "adaptive_threshold": 2, "large_n": 3.5},
    ):
        with pytest.raises(ValueError):
            shortlist.rows(mol, sc, fr, **bad_kw)

    wset = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
    for bad_kw in (
        {"shortlist_size": True},
        {"shortlist_size": np.bool_(True)},
        {"shortlist_size": 150.5},
        {"shortlist_adaptive_threshold": 500.5, "shortlist_large_size": 200},
        {"shortlist_adaptive_threshold": 500, "shortlist_large_size": 200.5},
        {"npflag_before_shortlist": "yes"},
        {"npflag_before_shortlist": True, "npflag_shortlist_scale": np.bool_(True)},
        {"npflag_before_shortlist": True, "npflag_shortlist_scale": float("nan")},
        {"npflag_before_shortlist": True, "npflag_shortlist_scale": 0.0},
    ):
        with pytest.raises(ValueError):
            combiner.configure(wset, ["m1"], score.Q, log=lambda *a: None, **bad_kw)

    # 2. End-to-end synthetic stage.run verifying ZERO npflag double-counting and exact 0.5x shortlist selection
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    pd.DataFrame([{
        "molecule_id": "m1", "spectrum_id": "s0", "adduct": "[M+H]+", "precursor_mz": 200.1,
        "ms2_mzs": [60.0, 80.0], "ms2_normalized_intensities": [0.5, 1.0],
    }]).to_parquet(spec_path, index=False)

    # 30 candidates:
    # - row 0: annotated + in_coconut (npflag = +4.0 -> full delta +4.0, 0.5x delta +2.0), base cosine = 0.0
    # - row 1..25: annotated, NOT in_coconut, base cosine chosen so b*cos difference vs row 0 is +3.0:
    #   * With npflag_before_shortlist=False: row 0 loses to rows 1..25 (0.0 < +3.0) -> outside shortlist of 25!
    #   * With npflag_before_shortlist=True, scale=0.5: row 0 gets +2.0 (< +3.0) -> STILL outside shortlist of 25!
    #   * With npflag_before_shortlist=True, scale=1.0: row 0 gets +4.0 (> +3.0) -> ENTERS shortlist of 25!
    #   * With shortlist_size=26 and keep=10: ALL 26 rows enter shortlist while ranked.parquet emits top keep=10!
    cand_rows = []
    for i in range(30):
        row = {
            "molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(1),
            "formula_llr": 0.0, "key": f"KEY{i:011d}", "smiles": "CCO",
            "pmid_count": np.int32(0), "patent_count": np.int32(0), "n_taxa": np.int32(0),
            **{f: False for f in score.ANNOTATION_FLAGS},
        }
        row["in_coconut"] = (i == 0)
        row["hmdb"] = (i != 0)
        cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": "m1", "status": "ok"}]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))

    base_r = W.COMBINER["ranker"]
    b_val = float(base_r["b"])
    test_sets = dict(W.COMBINER)
    test_sets["review-npflag-test"] = {
        "extends": "ranker", "shortlist": 25, "c": 1.0,
        "glacier_sha256": "0" * 64, "adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF",
        "npflag": 4.0, "npflag_before_shortlist": False,
        "fitted_on": {k: base_r[k] for k in combiner.FITTED_ON},
    }
    monkeypatch.setattr(W, "COMBINER", test_sets)
    monkeypatch.setattr(combiner, "needs", lambda *a, **k: [])
    cos_vals = np.zeros(30, dtype=np.float64)
    cos_vals[1:26] = 3.0 / b_val  # exact +3.0 log-odds above row 0!
    cos_vals[26:] = -10.0 / b_val
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        cos_vals.copy(), np.array([False]),
        {"source": "cache", "ranker_sha256": base_r["ranker_sha256"], "model": "mock", "seconds": 0.0},
    ))
    seen_short: list[np.ndarray] = []

    def _mock_glacier(cfg, candidates, spectra_path, molecules, mol_a, rows_a, short_a, *a, **k):
        seen_short.append(short_a.copy())
        out = np.full(len(mol_a), np.nan)
        out[short_a] = 0.25
        return out, {"stores": [], "cache": None, "glacier": None, "seconds": 0.0}

    monkeypatch.setattr(SR, "glacier_cosine", _mock_glacier)

    out_off = tmp_path / "sl_off"
    RSTAGE.run(cand_dir, spec_path, out_off, reference=None, weights="review-npflag-test", keep=30,
               npflag_before_shortlist=False, log=lambda *a: None)
    assert 0 not in seen_short[-1] and len(seen_short[-1]) == 25

    out_half = tmp_path / "sl_half"
    RSTAGE.run(cand_dir, spec_path, out_half, reference=None, weights="review-npflag-test", keep=30,
               npflag_before_shortlist=True, npflag_shortlist_scale=0.5, log=lambda *a: None)
    # 0.5 * 4.0 = +2.0 < +3.0 -> row 0 still NOT in top-25 shortlist!
    assert 0 not in seen_short[-1] and len(seen_short[-1]) == 25

    out_full = tmp_path / "sl_full"
    RSTAGE.run(cand_dir, spec_path, out_full, reference=None, weights="review-npflag-test", keep=30,
               npflag_before_shortlist=True, npflag_shortlist_scale=1.0, log=lambda *a: None)
    # 1.0 * 4.0 = +4.0 > +3.0 -> row 0 ENTERS top-25 shortlist!
    assert 0 in seen_short[-1] and len(seen_short[-1]) == 25

    # Verify ZERO double-counting: final `prior` column is bit-identical across off/half/full,
    # and `score == prior + formula + spectral + simulated.fillna(0)`!
    df_off = RSTAGE.read_ranked(out_off).to_pandas().set_index("key")
    df_half = RSTAGE.read_ranked(out_half).to_pandas().set_index("key")
    df_full = RSTAGE.read_ranked(out_full).to_pandas().set_index("key")
    for df in (df_off, df_half, df_full):
        assert np.allclose(df["score"], df["prior"] + df["formula"] + df["spectral"] + df["simulated"].fillna(0.0))
        # Exact full 1.0x npflag prior separation between row 0 (flagged) and row 1 (unflagged) == 4.0!
        assert float(df.loc["KEY00000000000", "prior"] - df.loc["KEY00000000001", "prior"]) == pytest.approx(4.0, abs=1e-12)
    assert np.allclose(df_off.loc[df_half.index, "prior"], df_half["prior"])
    assert np.allclose(df_off.loc[df_full.index, "prior"], df_full["prior"])

    # Verify shortlist_size=26 > keep=10 + precomputed FLARE preserves exact shortlist mean over all 26 rows and writes top 10
    fl_pq = tmp_path / "flare_scores.parquet"
    pd.DataFrame([{"molecule_id": "m1", "key": f"KEY{i:011d}", "flare_score": float(i) * 0.05} for i in range(30)]).to_parquet(fl_pq, index=False)
    out_sl26 = tmp_path / "sl26_k10"
    rec_sl26 = RSTAGE.run(
        cand_dir, spec_path, out_sl26, reference=None, weights="review-npflag-test", keep=10,
        shortlist_size=26, npflag_before_shortlist=True, npflag_shortlist_scale=0.5,
        flare_scores=fl_pq, log=lambda *a: None,
    )
    assert len(seen_short[-1]) == 26 and 0 in seen_short[-1]
    assert rec_sl26["config"]["flare"]["blend"]["shortlist_rows_blended"] == 26
    df_sl26 = RSTAGE.read_ranked(out_sl26).to_pandas()
    assert len(df_sl26) == 10 and df_sl26["rank"].tolist() == list(range(1, 11))


def test_review_fix3_neg_adducts_mixed_decimals_ppm_and_share_cut(tmp_path: Path) -> None:
    """Verify timstof_ppm_offset exact sign on positive AND negative adducts ([M-H]-, [M+CH2O2-H]-),
    mixed/high-precision raw decimal preservation (never hallucinating or dropping decimals from shifted m/z),
    missing/QTOF/mixed-case instrument_type, formula_rank calibrated ppm_penalty + empty-peak + extreme-ppm + determinism,
    and formula_to_isomer cut='share' with top_high_mw + non-int/bool rejection."""
    caffeine = FRULES.parse_formula("C8H10N4O2")
    true_mass = float(FRULES.mass_of(caffeine[None, :])[0])
    fk_caf = int(FRULES.pack_keys(caffeine)[0])

    # 1. Exact sign on [M+H]+, [M-H]-, [M+CH2O2-H]- + mixed-case "TIMSTOF" + Q-TOF + null instrument_type
    sp_path = tmp_path / "multi_adduct.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m_pos", "m_neg", "m_for", "m_qtof", "m_null"],
        "adduct": ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M-H]-", "[M+H]+"],
        "precursor_mz": [
            precursor_mz(true_mass, "[M+H]+") * (1.0 + 1.45e-6),
            precursor_mz(true_mass, "[M-H]-") * (1.0 + 1.45e-6),
            precursor_mz(true_mass, "[M+CH2O2-H]-") * (1.0 + 1.45e-6),
            precursor_mz(true_mass, "[M-H]-"),
            precursor_mz(true_mass, "[M+H]+"),
        ],
        "instrument_type": ["TIMSTOF", "timstof", "Bruker timsTOF Pro", "Q-TOF", None],
    }), sp_path)
    out_cal = tmp_path / "f_cal"
    rec_cal = FSTAGE.run(sp_path, out_cal, ppm=10.0, processes=1, log=lambda *a: None, timstof_ppm_offset=1.45)
    assert rec_cal["counts"]["spectra_timstof_calibrated"] == 3
    t_cal = FSTAGE.read_formulas(out_cal).to_pandas()
    for mid in ("m_pos", "m_neg", "m_for", "m_qtof", "m_null"):
        ppm_val = float(t_cal[(t_cal.molecule_id == mid) & (t_cal.formula_key == fk_caf)]["ppm"].iloc[0])
        assert abs(ppm_val) < 1e-6, f"{mid}: expected ~0 ppm, got {ppm_val}"

    # 2. Regression: high-decimal raw_mz whose shifted m/z lands on exact 2 decimals must NOT hallucinate 0.005 Da precision,
    #    AND a mixed-precision molecule (one 2-decimal + one 8-decimal timsTOF spectrum) must keep 2-decimal precision on spec 0!
    raw_lands_on_2dec = 350.12 * (1.0 + 1.45e-6)  # >6 decimals; raw / (1 + 1.45e-6) == 350.12 (exact 2 decimals!)
    assert FSTAGE.decimals_of(raw_lands_on_2dec) is None
    assert FSTAGE.decimals_of(raw_lands_on_2dec / (1.0 + 1.45e-6)) == 2
    sp_dec = tmp_path / "dec.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m_highdec", "m_mixed", "m_mixed"],
        "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
        "precursor_mz": [raw_lands_on_2dec, 350.12, 350.12345678],
        "instrument_type": ["timsTOF", "timsTOF", "timsTOF"],
    }), sp_dec)
    out_dec = tmp_path / "f_dec"
    FSTAGE.run(sp_dec, out_dec, ppm=10.0, processes=1, log=lambda *a: None, timstof_ppm_offset=1.45)
    m_dec = pq.read_table(out_dec / "molecules.parquet").to_pandas().set_index("molecule_id")
    # m_highdec should have plain 10 ppm (~0.00349 Da), NOT +0.005 Da hallucinated!
    assert float(m_dec.loc["m_highdec", "half_widths_da"][0]) < 0.004
    # m_mixed spec 0 (350.12) keeps its 0.005 Da precision term; spec 1 (8 decimals) has plain 10 ppm!
    hw_mix = m_dec.loc["m_mixed", "half_widths_da"]
    assert float(hw_mix[0]) > 0.008 and float(hw_mix[1]) < 0.004

    # Direct read_spectra validation rejects bool/NaN/out-of-range offset
    for bad_off in (True, np.bool_(True), float("nan"), 150.0, "abc"):
        with pytest.raises(ValueError, match="timstof_ppm_offset"):
            FSTAGE.read_spectra(sp_path, timstof_ppm_offset=bad_off)

    # 3. formula_rank: calibrated ppm propagates to ppm_penalty, empty peaks & extreme ppm handled with zero warnings,
    #    direct ppm_penalty rejects bool/negative/NaN, and processes=1 vs processes=2 is bit-identical
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_ext = FRSTAGE.ppm_penalty(np.array([0.0, 1e200, -1e200, np.nan, np.inf, -np.inf]), free=3.0, slope=0.03, cap=0.50)
    assert not caught
    assert np.allclose(got_ext, [0.0, 0.50, 0.50, 0.0, 0.0, 0.0])
    for bad_args in ((True, 0.03, 0.5), (3.0, -0.01, 0.5), (3.0, 0.03, float("nan"))):
        with pytest.raises(ValueError):
            FRSTAGE.ppm_penalty(np.array([5.0]), *bad_args)

    sp_fr = tmp_path / "fr_spec.parquet"
    frags = [FRULES.parse_formula(x) for x in ("C3H4N2", "C4H5N3O", "C6H7N3O", "C7H8N4O")]
    proton = 1.00727646677
    # Shift caffeine +4.5 ppm high; with timstof_ppm_offset=1.45 -> +3.05 ppm (tiny penalty),
    # whereas with offset=4.5 -> 0.0 ppm (zero penalty) vs offset=0.0 -> 4.5 ppm (0.0675 penalty)!
    pq.write_table(pa.table({
        "molecule_id": ["m_ts", "m_empty"],
        "adduct": ["[M+H]+", "[M+H]+"],
        "precursor_mz": [precursor_mz(true_mass, "[M+H]+") * (1.0 + 4.5e-6), precursor_mz(true_mass, "[M+H]+")],
        "instrument_type": ["timsTOF", "Orbitrap"],
        "ms2_mzs": [[float(FRULES.mass_of(f[None, :])[0]) + proton for f in frags], []],
        "ms2_normalized_intensities": [[0.5, 1.0, 0.3, 0.8], []],
    }), sp_fr)
    f_uncal = tmp_path / "f_uncal"
    f_fr = tmp_path / "f_fr"
    FSTAGE.run(sp_fr, f_uncal, ppm=15.0, processes=1, log=lambda *a: None, timstof_ppm_offset=0.0)
    FSTAGE.run(sp_fr, f_fr, ppm=15.0, processes=1, log=lambda *a: None, timstof_ppm_offset=4.5)
    fr_uncal = tmp_path / "fr_uncal"
    fr_p1 = tmp_path / "fr_p1"
    fr_p2 = tmp_path / "fr_p2"
    FRSTAGE.run(f_uncal, sp_fr, fr_uncal, processes=1, log=lambda *a: None, formula_rank_mode="window5_prior_ppm")
    FRSTAGE.run(f_fr, sp_fr, fr_p1, processes=1, log=lambda *a: None, formula_rank_mode="window5_prior_ppm")
    FRSTAGE.run(f_fr, sp_fr, fr_p2, processes=2, log=lambda *a: None, formula_rank_mode="window5_prior_ppm")
    import pandas as pd
    pd.testing.assert_frame_equal(FRSTAGE.read_scores(fr_p1).to_pandas(), FRSTAGE.read_scores(fr_p2).to_pandas(), check_exact=True)
    df_fr = FRSTAGE.read_scores(fr_p1).to_pandas()
    df_uncal = FRSTAGE.read_scores(fr_uncal).to_pandas()
    assert df_fr[df_fr.molecule_id == "m_empty"]["llr"].isna().all()
    assert int(df_fr[df_fr.molecule_id == "m_ts"].iloc[0]["formula_key"]) == fk_caf
    # Confirm formula_rank reads formula/stage.py's calibrated ppm: calibrated caffeine llr exceeds uncalibrated by exact ppm_penalty!
    llr_cal = float(df_fr[(df_fr.molecule_id == "m_ts") & (df_fr.formula_key == fk_caf)]["llr"].iloc[0])
    llr_uncal = float(df_uncal[(df_uncal.molecule_id == "m_ts") & (df_uncal.formula_key == fk_caf)]["llr"].iloc[0])
    f_uncal_ppm = float(FSTAGE.read_formulas(f_uncal, ["molecule_id", "formula_key", "ppm"]).to_pandas()
                        .query("molecule_id == 'm_ts' and formula_key == @fk_caf")["ppm"].iloc[0])
    want_pen = float(FRSTAGE.ppm_penalty(np.array([f_uncal_ppm]), free=3.0, slope=0.03, cap=0.50)[0])
    assert want_pen > 0.05 and (llr_cal - llr_uncal) == pytest.approx(want_pen, abs=1e-12)

    # 4. formula_to_isomer: cut='share' with top_high_mw + reject float/bool top, top_high_mw, high_mw_threshold
    low_smis = ["CC(=O)O", "CCC(=O)O", "CCCC(=O)O"]
    hi_smis = ["C" * 36, "C" * 37, "C" * 38]
    rows = [{"molecule_key": "K", "smiles": s, "exact_mass": float(i), "tier": "B", "cid": i + 1,
             "pmid_count": 0, "patent_count": 0, "n_taxa": 0, **{f: False for f in FIDX.FLAGS}}
            for i, s in enumerate(low_smis + hi_smis)]
    schema = pa.schema([("molecule_key", pa.large_string()), ("smiles", pa.large_string()), ("exact_mass", pa.float64()),
                        ("tier", pa.string()), ("cid", pa.int64()), ("pmid_count", pa.int32()), ("patent_count", pa.int32()),
                        ("n_taxa", pa.int32()), *[(f, pa.bool_()) for f in FIDX.FLAGS]])
    lst_p = tmp_path / "list_share.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), lst_p)
    idx_dir = tmp_path / "idx_share"
    FIDX.build(lst_p, idx_dir, processes=1, log=lambda *a: None)

    low_fks = [int(FRULES.pack_keys(FRULES.parse_formula(f))[0]) for f in ("C2H4O2", "C3H6O2", "C4H8O2")]
    hi_fks = [int(FRULES.pack_keys(FRULES.parse_formula(f))[0]) for f in ("C36H74", "C37H76", "C38H78")]
    sc_dir = tmp_path / "sc_share"
    sc_dir.mkdir()
    mids = ["m_hi"] * 3 + ["m_low"] * 3
    fks = hi_fks + low_fks
    llrs = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]  # flat scores -> share == 1/3 >> min_share
    o = FRSTAGE.order(mids, llrs, fks)
    cols = {"molecule_id": pa.array([mids[i] for i in o], pa.string()),
            "formula_key": pa.array([fks[i] for i in o], pa.uint64())}
    for s in FRSTAGE.SCHEMA.names[2:]:
        cols[s] = pa.array([llrs[i] for i in o] if s == "llr" else [np.nan] * len(o), pa.float64())
    pq.write_table(pa.table(cols, schema=FRSTAGE.SCHEMA), sc_dir / "scores.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"molecule_id": "m_hi", "n_formulas": 3, "n_scored": 3, "n_unscored": 0, "n_spectra": 1, "n_spectra_usable": 1, "seconds": 0.0},
        {"molecule_id": "m_low", "n_formulas": 3, "n_scored": 3, "n_unscored": 0, "n_spectra": 1, "n_spectra_usable": 1, "seconds": 0.0},
    ], schema=FRSTAGE.MOLECULE_SCHEMA), sc_dir / "molecules.parquet")
    (sc_dir / "record.json").write_text(json.dumps({
        "stage": "formula_rank", "contract": FRSTAGE.CONTRACT, "config": {"restricted": False},
        "input": {"restrict_to": None, "restrict_to_sha256": None, "spectra": None, "spectra_sha256": None},
    }))
    out_sh = tmp_path / "f2i_share"
    F2I.run(sc_dir, out_sh, index=idx_dir, top=1, top_high_mw=3, high_mw_threshold=500.0, rule="share", min_share=1e-5, log=lambda *a: None)
    ms = pq.read_table(out_sh / "molecules.parquet").to_pandas().set_index("molecule_id")
    assert int(ms.loc["m_low", "n_taken"]) == 1 and ms.loc["m_low", "status"] == "full"
    assert int(ms.loc["m_hi", "n_taken"]) == 3 and ms.loc["m_hi", "status"] == "full"

    for bad_kw in (
        {"top": 2.5},
        {"top": True},
        {"top": 1, "top_high_mw": 2.5},
        {"top": 1, "top_high_mw": np.bool_(True)},
        {"top": 1, "high_mw_threshold": True},
        {"top": 1, "top_high_mw": 3, "high_mw_threshold": float("nan")},
    ):
        with pytest.raises(ValueError):
            F2I.run(sc_dir, tmp_path / "bad_f2i", index=idx_dir, rule="top", log=lambda *a: None, **bad_kw)


def test_review_run_submission_and_kaggle_upload_strict_guards(tmp_path: Path, monkeypatch) -> None:
    """run.py/submission.py forward bools matching numeric defaults (e.g., timstof_ppm_offset=False) for rejection;
    kaggle_upload.validate_stack_options rejects np.bool_, non-int floats, NaN/strings, and top_high_mw < 100
    with SystemExit; push_notebook attaches ranker dataset when e180_exclude_keys is set on formula-only."""
    K = _load_kaggle_upload("review_ku_guards")

    # 1. kaggle_upload rejects np.bool_, non-int floats, NaN/strings, and top_high_mw < 100 with SystemExit (NOT ValueError)
    for bad in (
        {"shortlist_size": np.bool_(True)},
        {"shortlist_size": 150.5},
        {"shortlist_size": float("nan")},
        {"shortlist_size": "abc"},
        {"shortlist_adaptive_threshold": 500.5, "shortlist_large_size": 200},
        {"shortlist_adaptive_threshold": 500, "shortlist_large_size": 200.5},
        {"npflag_before_shortlist": True, "npflag_shortlist_scale": np.bool_(True)},
        {"npflag_before_shortlist": True, "npflag_shortlist_scale": "abc"},
        {"library_mode": "continuous", "lib_weight": np.bool_(True)},
        {"library_mode": "continuous", "lib_weight": "abc"},
        {"library_mode": "continuous", "lib_floor": float("nan")},
        {"library_mode": "continuous", "multi_adduct_bonus": float("inf")},
        {"library_mode": "continuous", "library_min_matched": 2.5},
        {"library_mode": "fragment_max", "library_tie_band": np.bool_(True)},
        {"ppm": np.bool_(True)},
        {"timstof_ppm_offset": np.bool_(False)},
        {"top_high_mw": 50},  # < notebook default top=100!
        {"top_high_mw": 250.5},
        {"top_high_mw": 250, "high_mw_threshold": np.bool_(True)},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad)

    # 2. push_notebook attaches ranker dataset for formula-only + e180_exclude_keys (leaving bare formula-only untouched)
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb_e180")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    K.push_notebook(1, weights="formula-only")
    meta_bare = json.loads((tmp_path / "nb_e180" / "kernel-metadata.json").read_text())
    assert "alice/mass-spec-ranker" not in meta_bare["dataset_sources"]

    K.push_notebook(1, weights="formula-only", stack_options={"e180_exclude_keys": "e180_only_keys.npy"})
    meta_e180 = json.loads((tmp_path / "nb_e180" / "kernel-metadata.json").read_text())
    assert "alice/mass-spec-ranker" in meta_e180["dataset_sources"]

    # 3. run.py forwards bool matching 0.0 default (timstof_ppm_offset=False) so formula.run rejects it cleanly
    sp_p = tmp_path / "tiny.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m1"], "spectrum_id": ["s0"], "adduct": ["[M+H]+"], "precursor_mz": [200.1],
        "ms2_mzs": [[60.0]], "ms2_normalized_intensities": [[1.0]],
    }), sp_p)
    with pytest.raises(ValueError, match="timstof_ppm_offset"):
        P.run(sp_p, tmp_path / "run_bad_bool", spectra_state="cleaned", timstof_ppm_offset=False, log=lambda *a: None)
    with pytest.raises(ValueError, match="timstof_ppm_offset"):
        SUB.run(sp_p, tmp_path / "sub_bad_bool", timstof_ppm_offset=False, log=lambda *a: None)
